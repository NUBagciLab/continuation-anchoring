"""The same drafts in every placement condition, and which value the model prefers at an open line (Table 1).

    python run.py placement --models qwen3-vl-4b --gpu 0

Needs the traces stage. Writes records.jsonl, continuations.jsonl, scored.jsonl, comparisons.jsonl, comparison_scored.jsonl
and summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..backend import Backend, has_image
from ..files import Progress, read_json, read_jsonl, resumable, save_once, write_json, write_jsonl
from ..placements import (build_placements, comparison_summary, contrast_bootstrap, load_settings, reference_agreement, restatement,
                          restatement_summary, score_comparisons)
from ..scoring import score_rows, summarize
from . import Run, generation_check, generation_items, joined, modality_then_length, stage_arguments

TRACE_FILES = ("drafts.jsonl", "trace_analysis.jsonl", "scored.jsonl")


def comparison_items(comparisons: list[dict], data: Path) -> list[tuple[str, dict]]:
    return [(c["id"], {"id": c["id"], "path": data / c["image_path"] if has_image(c["turns"]) else None, "turns": c["turns"],
                       "user_text": joined(c["turns"]), "prefix": c["prefix"], "candidates": c["candidates"], "meta": {}}) for c in comparisons]


def comparison_check(backend, items: list, outputs: dict, path: Path, count: int = 8) -> dict:
    """A few comparisons again, one at a time."""
    if path.exists():
        return read_json(path)
    gaps = []
    for key, item in sorted(items)[:count]:
        single, batched = backend.score_batch([item])[0]["logprobs"], outputs[key]["logprobs"]
        gaps.append(abs((single[0] - single[1]) - (batched[0] - batched[1])))
    report = {"items": len(gaps), "max_margin_difference": max(gaps, default=0.0), "head_check": backend.head_check}
    write_json(path, report)
    if report["max_margin_difference"] > 1.0:
        raise ValueError(f"Batched and single scores disagree: {report}")
    return report


def run_pipeline(backend, data: Path, families: dict, records: list[dict], comparisons: list[dict], report: dict, traces: Path,
                 settings: dict, out: Path, batch_size: int, comparison_batch_size: int) -> dict:
    progress, limit = Progress(out), settings["max_new_tokens"]
    items = generation_items(records, data)
    outputs = resumable(out / "continuations.jsonl", items, lambda batch: backend.generate_batch(batch, limit), "continuations", progress,
                        batch_size, modality_then_length)
    checks = {"generation": generation_check(backend, items, outputs, {r["id"]: r for r in records}, limit, out / "generation_check.json")}
    items = comparison_items(comparisons, data)
    scores = resumable(out / "comparison_scores.jsonl", items, backend.score_batch, "comparisons", progress, comparison_batch_size, modality_then_length)
    checks["comparisons"] = comparison_check(backend, items, scores, out / "comparison_check.json")

    analyses = {row["image_id"]: row for row in read_jsonl(traces / "trace_analysis.jsonl")}
    rows = score_rows(records, outputs, analyses)
    for row, record in zip(rows, records, strict=True):
        row.update(source_id=record["source_id"], condition=record["condition"],
                   **restatement(record, families[record["family_id"]], outputs[record["id"]]["raw_text"]))
    write_jsonl(out / "scored.jsonl", rows)
    comparison_rows = score_comparisons(comparisons, scores)
    write_jsonl(out / "comparison_scored.jsonl", comparison_rows)
    samples, seed = settings["bootstrap_samples"], settings["seed"]
    summary = {"batch_checks": checks, "reference_agreement": reference_agreement(rows, read_jsonl(traces / "scored.jsonl")),
               "generation": summarize(rows, report, {"bootstrap_samples": samples, "selection_seed": seed}),
               "contrasts_correct": contrast_bootstrap(rows, "correct", samples, seed),
               "restatement": restatement_summary(rows),
               "comparisons": comparison_summary(comparison_rows, rows, settings)}
    anchor = summary["reference_agreement"]["own_continue"]
    if anchor["pairs"] >= 20 and anchor["same_final_answer"] < 0.8:
        raise ValueError(f"own_continue does not reproduce the traces stage: {anchor}")
    return summary


def main():
    parser = stage_arguments(__doc__, batch_size=16, quick=True)
    parser.add_argument("--comparison-batch-size", type=int, default=8)
    args = parser.parse_args()
    settings = load_settings()
    run = Run(args, "placement", settings, {"traces": TRACE_FILES}, comparison_batch_size=args.comparison_batch_size)
    families = run.families()
    records, comparisons, report = build_placements(read_jsonl(run.inputs["traces"] / "drafts.jsonl"), families, settings)
    print(json.dumps({"model": run.model, **report}), flush=True)
    save_once(run.out / "records.jsonl", records)
    save_once(run.out / "comparisons.jsonl", comparisons)
    with run.recorded():
        summary = run_pipeline(run.load(Backend), run.data["labeled"], families, records, comparisons, report, run.inputs["traces"],
                               settings, run.out, run.batch_size, args.comparison_batch_size)
        run.finish(summary, len(records))


if __name__ == "__main__":
    main()
