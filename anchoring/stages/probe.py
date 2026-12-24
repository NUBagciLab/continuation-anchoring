"""Hidden states of every misreading prompt, and linear classifiers per layer that read the contradiction (Figure 2).

    python run.py probe --models qwen3-vl-4b --gpu 0

Needs the placement and strategies stages. Writes items.jsonl, oof_scores.jsonl (the score of each item from the folds that
did not contain its family), directions.npz and summary.json. Hidden states stay in memory.
"""
from __future__ import annotations

import gc
import json

import numpy as np

from ..files import read_jsonl, save_once, write_jsonl
from ..hidden import HiddenBackend, batch_check, extract, extraction_items, loader
from ..probe import LABELS, build_items, load_settings, run_analysis
from ..strategies import load_settings as strategy_settings
from . import Run, stage_arguments

PLACEMENT_FILES = ("records.jsonl", "scored.jsonl")
STRATEGY_FILES = ("greedy_scored.jsonl",)


def outcomes(run: Run) -> tuple[dict, dict]:
    """Scored rows of the placement stage by id, and of the strategies stage by (placement id, condition)."""
    scored = {row["id"]: row for row in read_jsonl(run.inputs["placement"] / "scored.jsonl")}
    strategy = {(row["placement_id"], row["condition"]): row for row in read_jsonl(run.inputs["strategies"] / "greedy_scored.jsonl")}
    return scored, strategy


def main():
    args = stage_arguments(__doc__).parse_args()
    settings = load_settings()
    run = Run(args, "probe", settings, {"placement": PLACEMENT_FILES, "strategies": STRATEGY_FILES})
    records = read_jsonl(run.inputs["placement"] / "records.jsonl")
    items, report = build_items(records, run.families(), strategy_settings()["texts"], settings, *outcomes(run))
    print(json.dumps({"model": run.model, **report}), flush=True)
    save_once(run.out / "items.jsonl", items)
    with run.recorded():
        backend = run.load(HiddenBackend)
        layers = backend.layer_info
        pairs = extraction_items(backend, items, run.data["labeled"])
        features = extract(backend, pairs, run.batch_size, run.progress)
        check = batch_check(backend, pairs, features, settings["batch_check_items"], settings["batch_check_min_cosine"], run.out)
        torch, device = backend.torch, backend.device
        backend.layers = backend.model = None
        del backend
        gc.collect()
        torch.cuda.empty_cache()
        run.progress("running", "classifiers", 0, layers["states"])
        summary, scores, directions = run_analysis(torch, items, loader(features, items), layers["states"], settings, device)
        write_jsonl(run.out / "oof_scores.jsonl", scores)
        np.savez(run.out / "directions.npz", **{f"{name}/{field}": np.asarray(value, dtype=np.float32)
                                                for name, fields in directions.items() for field, value in fields.items()})
        run.finish({"labels": list(LABELS), "layers": layers, "batch_check": check, "build_report": report, **summary}, len(items))


if __name__ == "__main__":
    main()
