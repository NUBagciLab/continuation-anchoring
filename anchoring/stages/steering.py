"""Steering with vectors read from the model's own hidden states, and ablation of the contradiction direction (Table 5).

    python run.py steering --models qwen3-vl-8b --gpu 0

Needs the placement and strategies stages. Vectors come from development families; layer, position and strength are chosen on
25 of them; every reported comparison is on 200 held-out families. Writes vectors.npz, feature_analysis.json, gate_scores.json,
selection.json, erasure.json, generations/, test_scored.jsonl and summary.json.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np

from ..backend import by_modality
from ..files import Progress, read_json, read_jsonl, resumable, save_once, write_json, write_jsonl
from ..hidden import HiddenBackend, batch_check, extract, extraction_items, loader
from ..placements import restatement
from ..probe import build_items
from ..scoring import score_rows
from ..steering import (ABLATIONS, WAIT, ablation_bases, analyse_features, candidate_states, compare, contradiction_curves, feature_items,
                        gated, generation_records, load_settings, metrics, same_drafts, select, split, sweep_configs)
from . import Run, generation_check, generation_items, modality_then_length, stage_arguments
from .probe import PLACEMENT_FILES, STRATEGY_FILES, outcomes

# The mean token state for the ablation comes from this many development prompts per condition.
MEAN_PROMPTS = 64


def apply_step(torch, hidden, step: dict):
    """One plan entry on a decoder layer's output [batch, tokens, hidden].

    "add" changes the last prompt token in the prefill pass (generation pads on the left, so it is the last
    column), and with mode "persistent" every generated token too. "project" sets every token's coordinates in a
    subspace to those of "center", the mean token state (mean-ablation): zeroing them also removes the offset that
    all tokens share, which breaks generation on some models. "chain" applies several steps in order. "measure" adds up
    the prefill tokens' states.
    """
    if step["kind"] == "chain":
        for part in step["steps"]:
            hidden = apply_step(torch, hidden, part)
        return hidden
    if step["kind"] == "project":
        h = hidden.float()
        return (h - ((h - step["center"]) @ step["value"]) @ step["value"].T).to(hidden.dtype)
    if step["kind"] == "measure":
        if hidden.shape[1] > 1:
            step["sum"] += hidden.double().sum((0, 1))
            step["count"] += hidden.shape[0] * hidden.shape[1]
        return hidden
    if hidden.shape[1] > 1:
        out = hidden.clone()
        out[:, -1] = (out[:, -1].float() + step["value"]).to(hidden.dtype)
        return out
    if step["mode"] == "persistent":
        return (hidden.float() + step["value"]).to(hidden.dtype)
    return hidden


class SteeringBackend(HiddenBackend):
    """HiddenBackend whose layer hooks first apply `plan` (state -> step), so steered states can be captured too."""

    max_batch = None

    def setup_hooks(self) -> dict:
        self.plan = {}
        return super().setup_hooks()

    def after_layer(self, state: int, output):
        hidden = output[0] if isinstance(output, tuple) else output
        step = self.plan.get(state)
        new = hidden if step is None else apply_step(self.torch, hidden, step)
        self.keep(new)
        if step is None:
            return None
        return (new, *output[1:]) if isinstance(output, tuple) else new

    def generate_batch(self, items: list[dict], limit: int, sampling: dict | None = None) -> list[dict]:
        """Out of memory: halve the batch for the rest of the run. The retry runs after the except block, since the
        exception's traceback holds the failed attempt's activations."""
        size = self.max_batch or len(items)
        if len(items) > size:
            return [r for start in range(0, len(items), size) for r in self.generate_batch(items[start:start + size], limit, sampling)]
        try:
            return by_modality(items, lambda group: self._generate_batch(group, limit, sampling))
        except self.torch.cuda.OutOfMemoryError:
            if len(items) == 1:
                raise
        gc.collect()
        self.torch.cuda.empty_cache()
        self.max_batch = len(items) // 2
        return self.generate_batch(items, limit, sampling)

    def add_plan(self, state: int, vector, alpha: float, mode: str) -> dict:
        """Add alpha times the vector at one state."""
        value = self.torch.tensor(alpha * vector, dtype=self.torch.float32, device=self.device)
        return {state: {"kind": "add", "mode": mode, "value": value}}

    def project_plan(self, bases: dict, centers: dict) -> dict:
        """Mean-ablate the subspace spanned by each state's basis."""
        tensor = lambda a: self.torch.tensor(a, dtype=self.torch.float32, device=self.device)
        return {state: {"kind": "project", "mode": None, "value": tensor(basis), "center": tensor(centers[state])}
                for state, basis in bases.items()}


def token_means(backend, records: list[dict], data: Path, states: range, path: Path) -> dict:
    """Mean state over every prefill token of development prompts, per state. One prompt at a time, so no token is padding."""
    if not path.exists():
        plan = {s: {"kind": "measure", "sum": 0, "count": 0} for s in states}
        backend.plan = plan
        try:
            for _, item in generation_items(records, data):
                backend.generate_batch([item], 1)
        finally:
            backend.plan = {}
        save_vectors(path, {str(s): (step["sum"] / step["count"]).cpu().numpy() for s, step in plan.items()})
    return {int(s): mean for s, mean in load_vectors(path).items()}


def hook_check(backend, item: dict, state: int, vector, out: Path) -> dict:
    """One prompt, unsteered and steered at the last token: the state moves by the vector there and nowhere earlier."""
    path = out / "hook_check.json"
    if path.exists():
        return read_json(path)
    base = backend.hidden_batch([item])[0]
    push = vector / np.linalg.norm(vector) * 0.5 * float(np.linalg.norm(base["end"][state].astype(np.float64)))
    backend.plan = backend.add_plan(state, push, 1.0, "last")
    try:
        steered = backend.hidden_batch([item])[0]
    finally:
        backend.plan = {}
    again = backend.hidden_batch([item])[0]
    f = lambda a: a.astype(np.float64)
    relative = lambda a, b: float(np.linalg.norm(f(a) - f(b)) / max(np.linalg.norm(f(b)), 1e-12))
    shift = f(steered["end"][state]) - f(base["end"][state])
    report = {"state": state, "item": item["id"],
              "cosine_shift_vector": float(shift @ push / (np.linalg.norm(shift) * np.linalg.norm(push))),
              "norm_ratio": float(np.linalg.norm(shift) / np.linalg.norm(push)),
              "earlier_end_states_changed": max(relative(steered["end"][s], base["end"][s]) for s in range(state)),
              "value_states_changed": max(relative(steered["value"][s], base["value"][s]) for s in range(len(base["value"]))),
              "next_end_state_changed": relative(steered["end"][state + 1], base["end"][state + 1]),
              "cleared_plan_differs": max(relative(again["end"][s], base["end"][s]) for s in range(len(base["end"])))}
    write_json(path, report)
    if not (report["cosine_shift_vector"] > 0.99 and abs(report["norm_ratio"] - 1) < 0.05 and report["earlier_end_states_changed"] < 1e-2
            and report["value_states_changed"] < 1e-2 and report["next_end_state_changed"] > 1e-2 and report["cleared_plan_differs"] < 1e-2):
        raise ValueError(f"Steering hook check failed: {report}")
    return report


def scored_rows(records: list[dict], outputs: dict, families: dict) -> list[dict]:
    """Scores, what each reply restates, and whether it says "wait"."""
    rows = score_rows(records, outputs, {})
    for row, record in zip(rows, records, strict=True):
        raw = outputs[record["id"]]["raw_text"]
        row.update(condition=record["condition"], literal_wait=bool(WAIT.search(raw)), **restatement(record, families[record["family_id"]], raw))
    return rows


class Generator:
    """Runs one configuration's generations into its own resumable file and scores them."""

    def __init__(self, backend, data: Path, families: dict, out: Path, limit: int, batch_size: int):
        self.backend, self.data, self.families, self.out = backend, data, families, out
        self.limit, self.batch_size, self.progress = limit, batch_size, Progress(out)

    def __call__(self, group: str, name: str, plan: dict, records: list[dict]) -> list[dict]:
        folder = self.out / "generations" / group
        folder.mkdir(parents=True, exist_ok=True)
        items = generation_items(records, self.data)
        self.backend.plan = plan
        try:
            outputs = resumable(folder / f"{name}.jsonl", items, lambda batch: self.backend.generate_batch(batch, self.limit),
                                f"{group}/{name}", self.progress, self.batch_size, modality_then_length)
            if name in ("none", "C") and group == "test":
                generation_check(self.backend, items, outputs, {r["id"]: r for r in records}, self.limit, self.out / f"generation_check_{name}.json")
        finally:
            self.backend.plan = {}
        return scored_rows(records, outputs, self.families)


def erasure(backend, items: list[dict], vectors: dict, centers: dict, n_states: int, data: Path, settings: dict, out: Path,
            batch_size: int) -> dict:
    """With the contradiction directions mean-ablated, can a newly fitted classifier still read it? Development families."""
    path = out / "erasure.json"
    if path.exists():
        return read_json(path)
    report = {}
    for condition in settings["ablation"]["conditions"]:
        subset = [i for i in items if i["condition"] == condition]
        pairs = extraction_items(backend, subset, data)
        backend.plan = backend.project_plan({s: vectors[f"ablate/{condition}/{s}"] for s in range(1, n_states - 1)}, centers[condition])
        try:
            features = extract(backend, pairs, batch_size, Progress(out))
        finally:
            backend.plan = {}
        report[condition] = contradiction_curves(backend.torch, list(range(len(subset))), subset, loader(features, subset), n_states,
                                                 ["end", "value"], settings, backend.device)
    write_json(path, report)
    return report


def save_vectors(path: Path, vectors: dict) -> None:
    np.savez(path, **{name: np.asarray(value, dtype=np.float32) for name, value in vectors.items()})


def load_vectors(path: Path) -> dict:
    with np.load(path) as data:
        return {name: data[name].astype(np.float64) for name in data.files}


def references(test_records: list[dict], scored: dict, strategy_scored: dict, gate: dict[str, float]) -> dict:
    """Earlier stages on the same test drafts: plain continuation, "Wait,", and "Wait," only where the gate flags."""
    plain = [scored[r["id"]] for r in test_records]
    wait = [{**strategy_scored[(r["id"], "wait_inline")], "id": r["id"]} for r in test_records]
    return {"own_continue": plain, "wait_inline": wait, "gated_wait": gated(wait, plain, gate)}


def run_pipeline(backend, items: list[dict], records: dict, parts: dict, families: dict, scored: dict, strategy_scored: dict,
                 settings: dict, data: Path, out: Path, batch_size: int) -> dict:
    torch, n_states, decoder_layers = backend.torch, backend.layer_info["states"], backend.layer_info["decoder_layers"]
    vectors_path, features_path, gate_path = out / "vectors.npz", out / "feature_analysis.json", out / "gate_scores.json"
    progress = Progress(out)
    if not (vectors_path.exists() and features_path.exists() and gate_path.exists()):
        chosen = feature_items(items, parts)
        pairs = extraction_items(backend, chosen, data)
        features = extract(backend, pairs, batch_size, progress)
        batch_check(backend, pairs, features, settings["batch_check_items"], settings["batch_check_min_cosine"], out)
        progress("running", "vectors", 0, n_states)
        vectors, report, gate = analyse_features(torch, chosen, loader(features, chosen), n_states, parts, settings, backend.device)
        del features
        gc.collect()
        save_vectors(vectors_path, vectors)
        write_json(gate_path, gate)
        write_json(features_path, report)
    vectors = load_vectors(vectors_path)
    report, gate = read_json(features_path), read_json(gate_path)
    states = candidate_states(settings, decoder_layers)
    test_own = generation_records(items, records, "own_continue", parts["test"])
    _, probe_item = extraction_items(backend, [i for i in items if i["key"] == test_own[0]["id"]], data)[0]
    checks = {"hook": hook_check(backend, probe_item, states[len(states) // 2], vectors[f"C/{states[len(states) // 2]}"], out),
              "batch": read_json(out / "batch_check.json")}
    ablated = range(1, n_states - 1)
    centers = {condition: token_means(backend, generation_records(items, records, condition, parts["dev"])[:MEAN_PROMPTS],
                                      data, ablated, out / f"token_means_{condition}.npz")
               for condition in settings["ablation"]["conditions"]}
    dev_items = [i for i in items if i["family_id"] in set(parts["dev"]) and i["condition"] in settings["ablation"]["conditions"]]
    checks["erasure"] = erasure(backend, dev_items, vectors, centers, n_states, data, settings, out, batch_size)
    gc.collect()
    torch.cuda.empty_cache()

    generate = Generator(backend, data, families, out, settings["max_new_tokens"], batch_size)
    plan_for = lambda c, vector: backend.add_plan(c["state"], vectors[f"{vector}/{c['state']}"], c["alpha"], c["mode"])

    # Sweep on development families.
    sweep_vectors = settings["sweep"]["vectors"] + (["B"] if report["fixed_vs_failed"]["use_B"] else [])
    configs = sweep_configs(settings, states, sweep_vectors)
    sweep_records = generation_records(items, records, "own_continue", parts["sweep"])
    sweep = {}
    for c in configs:
        rows = generate("sweep", c["name"], {} if c["vector"] is None else plan_for(c, "A/own_continue/end" if c["vector"] == "A" else c["vector"]),
                        sweep_records)
        sweep[c["name"]] = metrics(rows)
    chosen = select(sweep, configs, settings["sweep"]["min_parsed"])
    write_json(out / "selection.json", {"sweep": sweep, "chosen": chosen})

    # Held-out test families.
    c = chosen["C"]
    tests = {"none": {}, "A": plan_for(chosen["A"], "A/own_continue/end"), "C": plan_for(c, "C")}
    for control in settings["test_controls"]:
        tests[control] = plan_for(c, "next_scaled" if control == "next" else control)
    if "B" in chosen:
        tests["B"] = plan_for(chosen["B"], "B")
    test_rows = {name: generate("test", name, plan, test_own) for name, plan in tests.items()}
    same_drafts(test_rows)
    agreement = sum(r["final_answer"] == scored[r["id"]]["final_answer"] for r in test_rows["none"]) / len(test_own)
    checks["none_matches_own_continue"] = agreement
    checks["generation_batch_after_oom"] = backend.max_batch
    if agreement < 0.8:
        raise ValueError(f"Unsteered generation does not reproduce own_continue of the placement stage: {agreement:.3f}")
    gate_scores = {name: gate[str(chosen[name]["state"])] for name in chosen}
    for name in chosen:
        test_rows[f"gated_{name}"] = gated(test_rows[name], test_rows["none"], gate_scores[name])

    # Directional mean-ablation: every decoder output but the last, all positions.
    ablation_rows = {}
    for condition in settings["ablation"]["conditions"]:
        chosen_records = generation_records(items, records, condition, parts["test"])
        rows = {"none": test_rows["none"] if condition == "own_continue" else generate(f"ablation_{condition}", "none", {}, chosen_records)}
        for name in ABLATIONS:
            plan = backend.project_plan({s: ablation_bases(vectors, condition, s)[name] for s in ablated}, centers[condition])
            rows[f"ablate_{name}"] = generate(f"ablation_{condition}", f"ablate_{name}", plan, chosen_records)
        same_drafts(rows)
        ablation_rows[condition] = rows

    seed, samples = settings["seed"], settings["bootstrap_samples"]
    refs = references(test_own, scored, strategy_scored, gate[str(c["state"])])
    summary = {
        "checks": checks, "split": {k: len(v) for k, v in parts.items()}, "features": report,
        "selection": chosen, "sweep": sweep,
        "test": {"metrics": {name: metrics(rows) for name, rows in test_rows.items()},
                 "minus_none": compare(test_rows, "none", samples, seed),
                 "references": {name: metrics(rows) for name, rows in refs.items()},
                 "references_minus_plain": compare(refs, "own_continue", samples, seed)},
        "ablation": {condition: {"metrics": {name: metrics(r) for name, r in rows.items()}, "minus_none": compare(rows, "none", samples, seed)}
                     for condition, rows in ablation_rows.items()},
    }
    write_jsonl(out / "test_scored.jsonl", [{**r, "config": name} for name, rows in test_rows.items() for r in rows])
    return summary


def main():
    args = stage_arguments(__doc__, batch_size=16).parse_args()
    settings = load_settings()
    run = Run(args, "steering", settings, {"placement": PLACEMENT_FILES, "strategies": STRATEGY_FILES})
    records = read_jsonl(run.inputs["placement"] / "records.jsonl")
    scored, strategy_scored = outcomes(run)
    families = run.families()
    items, report = build_items(records, families, settings["texts"], settings, scored, strategy_scored)
    parts = split(items, settings)
    print(json.dumps({"model": run.model, **report, "split": {k: len(v) for k, v in parts.items()}}), flush=True)
    save_once(run.out / "items.jsonl", items)
    write_json(run.out / "split.json", parts)
    with run.recorded():
        summary = run_pipeline(run.load(SteeringBackend), items, {r["id"]: r for r in records}, parts, families, scored, strategy_scored,
                               settings, run.data["labeled"], run.out, run.batch_size)
        run.finish(summary, len(parts["test"]))


if __name__ == "__main__":
    main()
