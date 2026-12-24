"""Sampling, cues to think or wait, and reflection after answering, on the own_continue drafts.

    python run.py strategies --models qwen3-vl-4b --gpu 0
    python run.py strategies-200 --models qwen3-vl-4b --gpu 0     the subset of 200 families

Needs the traces and placement stages. Writes greedy_records.jsonl, sampled_records.jsonl, their outputs and scores, and
summary.json. The probe, steering and mediation stages read the outcomes of "Wait," from here.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..backend import Backend
from ..files import Progress, read_jsonl, resumable, save_once, write_jsonl
from ..placements import load_settings as placement_settings
from ..placements import restatement
from ..scoring import score_rows
from ..strategies import REFLECT, analyse, build_strategies, load_settings, reflection_view
from . import Run, generation_check, generation_items, modality_then_length, stage_arguments

PLACEMENT_FILES = ("records.jsonl", "continuations.jsonl", "scored.jsonl")


def sampling_check(records: list[dict], outputs: dict) -> dict:
    """The share of drafts whose k samples are all the same text; if that is every draft, nothing was sampled."""
    texts = {}
    for record in records:
        texts.setdefault(record["placement_id"], set()).add(outputs[record["id"]]["raw_text"])
    report = {"drafts": len(texts), "all_texts_identical": sum(len(v) == 1 for v in texts.values()) / max(1, len(texts))}
    if report["drafts"] >= 10 and report["all_texts_identical"] == 1.0:
        raise ValueError(f"Sampled continuations never differ: {report}")
    return report


def score_strategy(records: list[dict], results: dict, analyses: dict, families: dict) -> list[dict]:
    """Scored rows; a reflection that states no answer of its own leaves the first answer standing."""
    views, answered = [], {}
    for record in records:
        view, result = record, results[record["id"]]
        if record["condition"] in REFLECT:
            view, result, answered[record["id"]] = reflection_view(record, result)
        views.append((view, result))
    rows = score_rows([view for view, _ in views], {view["id"]: result for view, result in views}, analyses)
    for row, record in zip(rows, records, strict=True):
        row.update(placement_id=record["placement_id"], condition=record["condition"], sample_index=record.get("sample_index"),
                   first_pass_tokens=record["first_pass_tokens"], reflection_answered=answered.get(record["id"]),
                   **restatement(record, families[record["family_id"]], results[record["id"]]["raw_text"]))
    return rows


def run_pipeline(backend, data: Path, families: dict, greedy: list[dict], sampled: list[dict], placement_scored: list[dict],
                 analyses: dict, settings: dict, out: Path, batch_size: int) -> dict:
    progress, limit = Progress(out), settings["max_new_tokens"]
    items = generation_items(greedy, data)
    outputs = resumable(out / "greedy.jsonl", items, lambda batch: backend.generate_batch(batch, limit), "greedy", progress,
                        batch_size, modality_then_length)
    checks = {"generation": generation_check(backend, items, outputs, {r["id"]: r for r in greedy}, limit, out / "generation_check.json")}
    samples = resumable(out / "samples.jsonl", generation_items(sampled, data),
                        lambda batch: backend.generate_batch(batch, limit, settings["sampling"]), "samples", progress, batch_size, modality_then_length)
    checks["sampling"] = sampling_check(sampled, samples)
    greedy_rows, sample_rows = score_strategy(greedy, outputs, analyses, families), score_strategy(sampled, samples, analyses, families)
    write_jsonl(out / "greedy_scored.jsonl", greedy_rows)
    write_jsonl(out / "samples_scored.jsonl", sample_rows)
    chosen = {r["family_id"] for r in greedy}
    reused = [r for r in placement_scored if r["condition"] in settings["reused_conditions"] and r["family_id"] in chosen]
    return {"batch_checks": checks, "families": len(chosen), **analyse(greedy_rows, sample_rows, reused, settings)}


def main():
    parser = stage_arguments(__doc__, batch_size=16, quick=True)
    parser.add_argument("--subset", action="store_true", help="only the first 200 families in the fixed hash order")
    args = parser.parse_args()
    settings = load_settings()
    run = Run(args, "strategies-200" if args.subset else "strategies", settings,
              {"traces": ("trace_analysis.jsonl",), "placement": PLACEMENT_FILES})
    families, placement = run.families(), run.inputs["placement"]
    first_replies = {row["key"]: row for row in read_jsonl(placement / "continuations.jsonl")}
    greedy, sampled, report = build_strategies(read_jsonl(placement / "records.jsonl"), first_replies, placement_settings()["texts"], settings,
                                               settings["subset_families"] if args.subset else None)
    print(json.dumps({"model": run.model, **report}), flush=True)
    save_once(run.out / "greedy_records.jsonl", greedy)
    save_once(run.out / "sampled_records.jsonl", sampled)
    analyses = {row["image_id"]: row for row in read_jsonl(run.inputs["traces"] / "trace_analysis.jsonl")}
    with run.recorded():
        summary = run_pipeline(run.load(Backend), run.data["labeled"], families, greedy, sampled, read_jsonl(placement / "scored.jsonl"),
                               analyses, settings, run.out, run.batch_size)
        run.finish(summary, len(greedy) + len(sampled))


if __name__ == "__main__":
    main()
