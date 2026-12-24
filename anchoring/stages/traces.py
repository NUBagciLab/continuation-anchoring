"""The model's own answers to every chart (traces), the drafts built from them, and their first continuations.

    python run.py traces --models qwen3-vl-4b --gpu 0

Writes traces.jsonl, drafts.jsonl (each draft with both charts, as the model's own reply and quoted in the user's message),
continuations.jsonl, scored.jsonl and summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..backend import Backend
from ..drafts import build_records, trace_prompt
from ..files import Progress, read_json, resumable, save_once, write_json, write_jsonl
from ..scoring import extract_answer, score_rows, summarize
from . import Run, quick_families, stage_arguments


def trace_items(families: dict[str, dict], images: list[dict], data: Path, settings: dict) -> list[tuple[str, dict]]:
    items = []
    for image in sorted(images, key=lambda r: (r["family_id"], r["view_index"])):
        prompt = trace_prompt(families[image["family_id"]]["question"], settings)
        items.append((image["image_id"], {"path": data / image["path"], "user_text": prompt, "prefix": "",
                                          "meta": {"family_id": image["family_id"], "view_index": image["view_index"], "user_text": prompt}}))
    return items


def batch_check(backend, items: list, traces: dict, families: dict, limit: int, out: Path, count: int = 16) -> dict:
    """A few traces again, one at a time: batching may change bfloat16 rounding, not the answers."""
    path = out / "batch_check.json"
    if path.exists():
        return read_json(path)
    identical = same_answer = 0
    sample = items[:count]
    for key, item in sample:
        single = backend.generate_from(item["path"], item["user_text"], item["prefix"], limit)["raw_text"]
        batched = traces[key]["raw_text"]
        family = families[item["meta"]["family_id"]]
        identical += single == batched
        same_answer += extract_answer(single, family["task"], family["labels"])["answer"] == extract_answer(batched, family["task"], family["labels"])["answer"]
    report = {"items": len(sample), "identical_text": identical, "same_final_answer": same_answer}
    write_json(path, report)
    if same_answer < 0.75 * len(sample):
        raise ValueError(f"Batched and single generation disagree: {report}")
    return report


def run_pipeline(backend, data: Path, families: list[dict], images: list[dict], settings: dict, out: Path, batch_size: int = 1) -> dict:
    progress, limits = Progress(out), settings["max_new_tokens"]
    by_id = {f["family_id"]: f for f in families}

    def generate(limit):
        if batch_size > 1:
            return lambda batch: backend.generate_batch(batch, limit)
        return lambda batch: [backend.generate_from(item["path"], item["user_text"], item["prefix"], limit) for item in batch]

    items = trace_items(by_id, images, data, settings)
    traces = resumable(out / "traces.jsonl", items, generate(limits["trace"]), "traces", progress, batch_size)
    if batch_size > 1:
        print(json.dumps({"batch_check": batch_check(backend, items, traces, by_id, limits["trace"], out)}), flush=True)

    records, eligibility, analyses = build_records(families, images, traces, settings)
    save_once(out / "drafts.jsonl", records)
    write_json(out / "eligibility.json", eligibility)
    write_jsonl(out / "trace_analysis.jsonl", [{"image_id": k, **v} for k, v in sorted(analyses.items())])

    items = [(r["id"], {"path": data / r["image_path"], "user_text": r["user_text"], "prefix": r["assistant_prefix"], "meta": {}}) for r in records]
    outputs = resumable(out / "continuations.jsonl", items, generate(limits["continuation"]), "continuations", progress, batch_size)
    rows = score_rows(records, outputs, analyses)
    write_jsonl(out / "scored.jsonl", rows)
    return summarize(rows, eligibility, settings)


def main():
    args = stage_arguments(__doc__, quick=True).parse_args()
    run = Run(args, "traces", {}, {})
    families, images = list(run.families().values()), run.images()
    if run.quick:
        chosen = set(quick_families(families))
        families = [f for f in families if f["family_id"] in chosen]
        images = [i for i in images if i["family_id"] in chosen]
    with run.recorded():
        summary = run_pipeline(run.load(Backend), run.data["labeled"], families, images, run.config["drafts"], run.out, run.batch_size)
        run.finish(summary, summary["records"])


if __name__ == "__main__":
    main()
