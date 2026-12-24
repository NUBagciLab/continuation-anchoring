"""Do the likelihood and a linear probe also flag the models' own misreadings?

    python run.py natural-detection --models qwen3-vl-4b --gpu 0

Needs the natural stage; one forward pass per own_continue draft. Scores from the draft's values:

- nll_read: mean over the misread values (or over all needed values if none is misread), as for planted misreadings;
- nll_max, nll_mean, not_top: over all needed values, so a detector need not know which value is wrong.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..backend import render_turns
from ..classifiers import auroc, condition_layer, family_draws, family_folds, weighted_auroc
from ..drafts import required_labels
from ..files import read_json, read_jsonl, write_jsonl
from ..hidden import ValueBackend, forward_in_length_order, offset_tokenizer, value_tails
from ..probe import load_settings
from ..scoring import interval
from . import Run, stage_arguments
from .likelihood import FPRS, oof_flags
from .natural import unbracketed

SCORES = ("nll_read", "nll_max", "nll_mean", "not_top")


def build_items(records: list[dict], scored: dict, families: dict, data: Path, tokenizer, processor) -> tuple[list[dict], dict]:
    """The own_continue drafts with the value tokens of every period the question needs."""
    items, report = [], {"records": 0, "skipped": {}}
    for record in records:
        if record["condition"] != "own_continue":
            continue
        report["records"] += 1
        family = families[record["family_id"]]
        labels = required_labels(family)
        draft = record["assistant_prefix"][:record["draft_chars"]] if record["draft_chars"] else record["assistant_prefix"]
        text = render_turns(processor, record["turns"], record["assistant_prefix"])
        try:
            tails, tail_ids = value_tails(tokenizer, text, draft, labels, unbracketed(draft))
        except ValueError as error:
            reason = str(error).split(" for ")[0]
            report["skipped"][reason] = report["skipped"].get(reason, 0) + 1
            continue
        row = scored.get(record["id"], {})
        items.append({"id": record["id"], "family_id": record["family_id"], "chart_type": record["chart_type"], "task": record["task"],
                      "contradicted": not record["prefix_supported"], "misread": sorted(record["misread"]), "labels": labels,
                      "correct": row.get("correct"), "path": data / record["image_path"], "turns": record["turns"],
                      "prefix": record["assistant_prefix"], "digit_tails": tails, "tail_ids": tail_ids})
    report["items"] = len(items)
    report["contradicted"] = sum(i["contradicted"] for i in items)
    return items, report


def detector_scores(item: dict, values: list[dict]) -> dict:
    """Mean negative log-likelihood of the misread values, and scores that need not know which value is wrong."""
    nll = {label: -v["logp"] for label, v in zip(item["labels"], values)}
    read = item["misread"] if item["contradicted"] else item["labels"]
    return {"value_nll": {k: round(v, 5) for k, v in nll.items()},
            "nll_read": round(sum(nll[label] for label in read) / len(read), 5),
            "nll_max": round(max(nll.values()), 5), "nll_mean": round(sum(nll.values()) / len(nll), 5),
            "not_top": float(not all(v["top"] for v in values))}


def report_scores(torch, rows: list[dict], folds, draws, device) -> dict:
    contradicted = np.array([r["contradicted"] for r in rows])
    truth = torch.tensor(contradicted, device=device)
    report = {}
    for name in SCORES:
        scores = np.array([r[name] for r in rows], dtype=float)
        s = torch.tensor(scores, dtype=torch.float64, device=device)
        entry = {"auroc": round(auroc(torch, s, truth), 4), "ci95": interval(weighted_auroc(torch, s, truth, draws).tolist())}
        if name != "not_top":
            for fpr in FPRS:
                flags = oof_flags(scores, contradicted, folds, fpr)
                entry[f"oof_flags_at_fpr_{fpr}"] = {"tpr": round(float(flags[contradicted].mean()), 4),
                                                    "fpr": round(float(flags[~contradicted].mean()), 4)}
        report[name] = entry
    return report


def probe_scores(torch, states, rows: list[dict], settings: dict, folds_t, draws, device) -> dict:
    Y = torch.tensor([[float(r["contradicted"])] for r in rows], dtype=torch.float64, device=device)
    truth = Y[:, 0] > 0.5
    n_states = states.shape[1]
    gate_state = 2 * n_states // 3
    curve, report = [], {"states": n_states, "gate_state": gate_state}
    for layer in range(n_states):
        X = torch.from_numpy(np.ascontiguousarray(states[:, layer])).to(device=device, dtype=torch.float64)
        oof = condition_layer(torch, X, Y, folds_t, settings["ridge_grid"], settings["folds"])["oof"][:, 0]
        curve.append(round(auroc(torch, oof, truth), 4))
        if layer == gate_state:
            report["gate_state"] = {"auroc": curve[-1], "ci95": interval(weighted_auroc(torch, oof, truth, draws).tolist()),
                                    "flags_tpr": round(float((oof[truth] > 0.5).double().mean()), 4),
                                    "flags_fpr": round(float((oof[~truth] > 0.5).double().mean()), 4)}
            for r, value in zip(rows, oof.tolist()):
                r["probe_gate"] = round(value, 5)
    report["curve"] = curve
    report["best"] = {"layer": int(max(range(n_states), key=lambda n: curve[n])), "auroc": max(curve)}
    return report


def main():
    args = stage_arguments(__doc__).parse_args()
    settings = load_settings()
    run = Run(args, "natural-detection", settings, {"natural": ("records.jsonl", "scored.jsonl", "summary.json")}, data=("unlabeled",))
    natural, data = run.inputs["natural"], run.data["unlabeled"]
    records = read_jsonl(natural / "records.jsonl")
    scored = {r["id"]: r for r in read_jsonl(natural / "scored.jsonl")}
    with run.recorded():
        backend = run.load(ValueBackend)
        torch, device = backend.torch, backend.device
        tokenizer = offset_tokenizer(backend.processor, backend.model_path)
        items, report = build_items(records, scored, run.families("unlabeled"), data, tokenizer, backend.processor)
        print(json.dumps({"model": run.model, **report}), flush=True)
        results = forward_in_length_order(backend, items, run.batch_size, run.progress, "forward")
        rows = [{"id": i["id"], "family_id": i["family_id"], "chart_type": i["chart_type"], "task": i["task"],
                 "contradicted": i["contradicted"], "correct": i["correct"], **detector_scores(i, r["values"])}
                for i, r in zip(items, results)]
        fold_map = family_folds((r["family_id"] for r in rows), settings["folds"], settings["seed"])
        folds = np.array([fold_map[r["family_id"]] for r in rows])
        family_ids = {f: n for n, f in enumerate(sorted({r["family_id"] for r in rows}))}
        index = torch.tensor([family_ids[r["family_id"]] for r in rows], device=device)
        draws = family_draws(torch, index, len(family_ids), settings["bootstrap_samples"], settings["seed"])
        summary = {"build": report, "families": len(family_ids), "detector": report_scores(torch, rows, folds, draws, device),
                   "probe": probe_scores(torch, np.stack([r["end"] for r in results]), rows, settings, torch.tensor(folds, device=device), draws, device),
                   "by_chart": {c: {"contradicted": sum(r["contradicted"] for r in rows if r["chart_type"] == c),
                                    "supported": sum(not r["contradicted"] for r in rows if r["chart_type"] == c)}
                                for c in sorted({r["chart_type"] for r in rows})},
                   "natural_recovery": {k: v for k, v in read_json(natural / "summary.json")["cells"].items() if k.endswith("/contradicted")}}
        write_jsonl(run.out / "items.jsonl", rows)
        run.finish(summary, len(items))


if __name__ == "__main__":
    main()
