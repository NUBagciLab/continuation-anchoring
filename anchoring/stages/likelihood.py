"""The model's own likelihood of a misread value as a detector, and the same drafts on charts without printed values.

    python run.py likelihood --models qwen3-vl-4b --gpu 0

Needs the placement stage. One forward pass per own_continue draft and chart gives the log-probability of the edited values,
which needs no training, and the hidden states for probes on both chart sets. With --continuations the drafts are also
continued on the unlabeled charts. Writes items_labeled.jsonl, items_unlabeled.jsonl and summary.json (the likelihood gate of
Table 4).
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

import numpy as np

from ..backend import render_turns
from ..classifiers import auroc, condition_layer, family_draws, family_folds, weighted_auroc
from ..files import hash_id, read_jsonl, resumable, save_once, write_jsonl
from ..hidden import ValueBackend, forward_in_length_order, locate, offset_tokenizer, value_tails
from ..placements import join, restatement
from ..probe import build_items
from ..probe import load_settings as probe_settings
from ..scoring import interval, rounded_interval, score_rows
from ..strategies import load_settings as strategy_settings
from . import Run, generation_items, modality_then_length, stage_arguments
from .probe import PLACEMENT_FILES

KINDS = ("labeled", "unlabeled")
CONDITIONS = ("own_continue", "user_neutral", "wait_inline")
FPRS = (0.01, 0.05)


def oof_flags(scores, contradicted, folds, fpr: float):
    """Flag with a threshold set on the supported drafts of the other folds, so that about `fpr` of them are flagged."""
    flags = np.zeros(len(scores), dtype=bool)
    for k in np.unique(folds):
        train = (folds != k) & ~contradicted
        threshold = np.quantile(scores[train], 1 - fpr)
        flags[folds == k] = scores[folds == k] > threshold
    return flags


def detector_report(torch, rows: list[dict], folds, draws, device) -> dict:
    """How well each score separates contradicted from supported drafts, and fixed-rate flags from the likelihood."""
    contradicted = np.array([r["contradicted"] for r in rows])
    truth = torch.tensor(contradicted, device=device)
    report = {}
    for name in ("nll", "first_entropy", "not_top"):
        scores = np.array([r[name] for r in rows], dtype=float)
        s = torch.tensor(scores, dtype=torch.float64, device=device)
        entry = {"auroc": round(auroc(torch, s, truth), 4),
                 "ci95": interval(weighted_auroc(torch, s, truth, draws).tolist())}
        known = np.array([r["contradicted"] and r["correct"] is not None for r in rows])
        if known.sum() > 10:
            fixed = np.array([bool(r["correct"]) for r, k in zip(rows, known) if k])
            if 0 < fixed.sum() < len(fixed):
                entry["fixed_vs_failed_auroc"] = round(auroc(torch, torch.tensor(scores[known], dtype=torch.float64, device=device),
                                                             torch.tensor(fixed, device=device)), 4)
        if name == "nll":
            for fpr in FPRS:
                flags = oof_flags(scores, contradicted, folds, fpr)
                entry[f"oof_flags_at_fpr_{fpr}"] = {"tpr": round(float(flags[contradicted].mean()), 4),
                                                    "fpr": round(float(flags[~contradicted].mean()), 4)}
                for r, f in zip(rows, flags):
                    r[f"nll_flag_{fpr}"] = bool(f)
        report[name] = entry
    return report


def probe_report(torch, states: dict, rows: dict, settings: dict, folds_t, draws, device) -> dict:
    """Probes on labeled and unlabeled charts per state, and the labeled probe applied to unlabeled charts."""
    grid, n_folds = settings["ridge_grid"], settings["folds"]
    Y = torch.tensor([[float(r["contradicted"])] for r in rows["labeled"]], dtype=torch.float64, device=device)
    truth = Y[:, 0] > 0.5
    n_states = states["labeled"].shape[1]
    curves = {kind: [] for kind in KINDS}
    curves["labeled_to_unlabeled"] = []
    gate_state = 2 * n_states // 3
    oof_gate = {}
    for layer in range(n_states):
        fitted = {}
        for kind in KINDS:
            X = torch.from_numpy(np.ascontiguousarray(states[kind][:, layer])).to(device=device, dtype=torch.float64)
            fitted[kind] = (X, condition_layer(torch, X, Y, folds_t, grid, n_folds))
            curves[kind].append(round(auroc(torch, fitted[kind][1]["oof"][:, 0], truth), 4))
        X_unl = fitted["unlabeled"][0]
        scores = torch.zeros(len(X_unl), dtype=torch.float64, device=device)
        for model in fitted["labeled"][1]["models"]:
            mask = folds_t == model["fold"]
            scores[mask] = ((X_unl[mask] - model["mean"]) / model["scale"]) @ model["weight"] + model["offset"]
        curves["labeled_to_unlabeled"].append(round(auroc(torch, scores, truth), 4))
        if layer == gate_state:
            for kind in KINDS:
                oof_gate[kind] = fitted[kind][1]["oof"][:, 0]
            oof_gate["labeled_to_unlabeled"] = scores
    report = {"states": n_states, "gate_state": gate_state, "curves": curves}
    for name, scores in oof_gate.items():
        report[f"gate_state_{name}"] = {"auroc": round(auroc(torch, scores, truth), 4),
                                        "ci95": interval(weighted_auroc(torch, scores, truth, draws).tolist()),
                                        "flags_tpr": round(float((scores[truth] > 0.5).double().mean()), 4),
                                        "flags_fpr": round(float((scores[~truth] > 0.5).double().mean()), 4)}
        for r, s in zip(rows["unlabeled" if name != "labeled" else "labeled"], scores.tolist()):
            r[f"probe_{name}"] = round(s, 5)
    return report


def continuation_records(records: list[dict], items: list[dict], unlabeled: dict, wait: str) -> list[dict]:
    """The same drafts on the unlabeled charts: as the model's own reply, quoted by the user, and with "Wait,"."""
    keep = {(i["family_id"], i["source_id"]) for i in items}
    wanted = [r for r in records if r["error"] == "observation" and (r["family_id"], r["source_id"]) in keep
              and r["condition"] in ("own_continue", "user_neutral")]
    out = []
    for r in wanted:
        moved = {**r, "image_path": unlabeled[(r["family_id"], r["image_view"])], "image_id": f"unlabeled:{r['image_id']}"}
        out.append({**moved, "id": hash_id(r["id"], "unlabeled"), "placement_id": r["id"]})
        if r["condition"] == "own_continue":
            out.append({**moved, "id": hash_id(r["id"], "unlabeled", "wait_inline"), "placement_id": r["id"],
                        "condition": "wait_inline", "placement": "wait_inline", "assistant_prefix": join(r["assistant_prefix"], wait)})
    return out


def continuation_summary(rows: list[dict], records: dict, outputs: dict, families: dict) -> dict:
    result = {"cells": {}, "restatement": {}, "by_chart": {}, "contrasts": {}}
    cells = defaultdict(list)
    for row in rows:
        cells[(row["placement"], row["prefix_supported"])].append(row)
    for (condition, supported), group in sorted(cells.items()):
        name = f"{condition}/{'supported' if supported else 'contradicted'}"
        result["cells"][name] = {"n": len(group), "rate": round(100 * sum(r["correct"] for r in group) / len(group), 2)}
        if not supported:
            kinds = defaultdict(int)
            recovered = defaultdict(int)
            for r in group:
                kind = restatement(records[r["id"]], families[r["family_id"]], outputs[r["id"]]["raw_text"])["restatement"]
                kinds[kind] += 1
                recovered[kind] += r["correct"]
            result["restatement"][condition] = {"all": dict(sorted(kinds.items())), "recovered": dict(sorted(recovered.items()))}
            for chart in sorted({r["chart_type"] for r in group}):
                part = [r for r in group if r["chart_type"] == chart]
                result["by_chart"][f"{condition}/{chart}"] = {"n": len(part), "recovery": round(100 * sum(r["correct"] for r in part) / len(part), 2)}
    rng = random.Random(20261108)
    by_draft = defaultdict(dict)
    for row in rows:
        key = (row["family_id"], row["image_view"], records[row["id"]]["prefix_kind"], row["prefix_supported"])
        by_draft[key][row["placement"]] = row["correct"]
    for supported in (False, True):
        families_rows = defaultdict(list)
        for (family, _, _, kind), outcome in by_draft.items():
            if kind == supported and all(c in outcome for c in CONDITIONS):
                families_rows[family].append(outcome)
        names = sorted(families_rows)
        for contrast, (a, b) in {"user_minus_own": ("user_neutral", "own_continue"), "wait_minus_own": ("wait_inline", "own_continue")}.items():
            def effect(sample):
                diffs = [o[a] - o[b] for f in sample for o in families_rows[f]]
                return 100 * sum(diffs) / len(diffs)
            if not names:
                continue
            draws = [effect([rng.choice(names) for _ in names]) for _ in range(1000)]
            result["contrasts"][f"{contrast}/{'supported' if supported else 'contradicted'}"] = {
                "estimate": round(effect(names), 2), "ci95": rounded_interval(draws, 2), "families": len(names)}
    return result


def item_row(item: dict, values: list[dict], chart_type: str, labeled: bool) -> dict:
    return {"key": item["key"], "family_id": item["family_id"], "source_id": item["source_id"], "image_view": item["image_view"],
            "draft_view": item["draft_view"], "task": item["task"], "chart_type": chart_type, "contradicted": item["contradicted"],
            "correct": item["correct"] if labeled else None, "edited_labels": item["edited_labels"],
            "value_logp": [round(v["logp"], 5) for v in values],
            "nll": round(-sum(v["logp"] for v in values) / len(values), 5),
            "first_entropy": round(sum(v["first_entropy"] for v in values) / len(values), 5),
            "not_top": float(not all(v["top"] for v in values))}


def main():
    parser = stage_arguments(__doc__)
    parser.add_argument("--continuations", action="store_true", help="also continue the drafts on the unlabeled charts")
    args = parser.parse_args()
    settings = {**probe_settings(), "conditions": ["own_continue"], "phrase_conditions": []}
    run = Run(args, "likelihood", settings, {"placement": PLACEMENT_FILES}, data=KINDS, continuations=args.continuations)
    placement, families = run.inputs["placement"], run.families()
    records = read_jsonl(placement / "records.jsonl")
    scored = {row["id"]: row for row in read_jsonl(placement / "scored.jsonl")}
    unlabeled = {(r["family_id"], r["view_index"]): r["path"] for r in run.images("unlabeled")}
    items, report = build_items(records, families, {}, settings, scored)
    print(json.dumps({"model": run.model, **report}), flush=True)
    with run.recorded():
        backend = run.load(ValueBackend)
        torch, device = backend.torch, backend.device
        tokenizer, prepared = offset_tokenizer(backend.processor, backend.model_path), []
        for item in items:
            text = render_turns(backend.processor, item["turns"], item["prefix"])
            locate(tokenizer, text, item)
            tails, tail_ids = value_tails(tokenizer, text, item["draft"], item["edited_labels"])
            prepared.append({"id": item["key"], "turns": item["turns"], "prefix": item["prefix"], "digit_tails": tails, "tail_ids": tail_ids})
        states, rows = {}, {}
        for kind in KINDS:
            paths = [i["image_path"] if kind == "labeled" else unlabeled[(i["family_id"], i["image_view"])] for i in items]
            batch = [{**p, "path": run.data[kind] / path} for p, path in zip(prepared, paths)]
            results = forward_in_length_order(backend, batch, run.batch_size, run.progress, f"forward/{kind}")
            states[kind] = np.stack([r["end"] for r in results])
            rows[kind] = [item_row(i, r["values"], families[i["family_id"]]["chart_type"], kind == "labeled") for i, r in zip(items, results)]
        fold_map = family_folds((r["family_id"] for r in rows["labeled"]), settings["folds"], settings["seed"])
        folds = np.array([fold_map[r["family_id"]] for r in rows["labeled"]])
        family_ids = {f: n for n, f in enumerate(sorted({r["family_id"] for r in rows["labeled"]}))}
        index = torch.tensor([family_ids[r["family_id"]] for r in rows["labeled"]], device=device)
        draws = family_draws(torch, index, len(family_ids), settings["bootstrap_samples"], settings["seed"])
        summary = {"items": len(items), "families": len(family_ids),
                   "detector": {kind: detector_report(torch, rows[kind], folds, draws, device) for kind in KINDS},
                   "probe": probe_report(torch, states, rows, settings, torch.tensor(folds, device=device), draws, device)}
        for kind in KINDS:
            write_jsonl(run.out / f"items_{kind}.jsonl", rows[kind])
        if args.continuations:
            del states
            continued = continuation_records(records, items, unlabeled, strategy_settings()["texts"]["wait"])
            save_once(run.out / "continuation_records.jsonl", continued)
            limit = run.config["drafts"]["max_new_tokens"]["continuation"]
            outputs = resumable(run.out / "continuations.jsonl", generation_items(continued, run.data["unlabeled"]),
                                lambda b: backend.generate_batch(b, limit), "continuations", run.progress, run.batch_size, modality_then_length)
            scored_rows = score_rows(continued, outputs, {})
            write_jsonl(run.out / "continuation_scored.jsonl", scored_rows)
            summary["unlabeled_continuation"] = continuation_summary(scored_rows, {r["id"]: r for r in continued}, outputs, families)
        run.finish(summary, len(items))


if __name__ == "__main__":
    main()
