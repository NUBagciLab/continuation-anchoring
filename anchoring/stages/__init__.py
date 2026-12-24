"""The experiment stages, one module each, and what they share: arguments, folders, checked inputs, resumable runs.

A stage writes to runs/<stage>/<model>/ and reads the folders of earlier stages. A run can be stopped and started again; it
refuses to continue if its settings, code, data or inputs have changed.
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

from ..backend import has_image, joined, modality_then_length
from ..files import (ROOT, Progress, file_hashes, is_complete, read_json, read_jsonl, settings_hash, source_hashes,
                     start_or_resume, write_json)
from ..models import prepared_model
from ..scoring import extract_answer

DATA_FILES = ("families.jsonl", "images.jsonl")


def stage_arguments(description: str, batch_size: int = 8, quick: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="a slug from configs/models.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--batch-size", type=int, default=batch_size)
    if quick:
        parser.add_argument("--quick", action="store_true", help="24 families only, in runs/quick: a test of the setup")
    return parser


def quick_families(families: list[dict]) -> list[str]:
    """24 families: for every chart type and question type, one short easy-to-confuse chart and one long clear one."""
    chosen = {}
    for family in sorted(families, key=lambda f: f["family_id"]):
        sampling = family["sampling"]
        if (sampling["elements"], sampling["band"]) in ((4, "small"), (6, "large")):
            chosen.setdefault((family["chart_type"], family["task"], sampling["elements"]), family["family_id"])
    return sorted(chosen.values())


class Run:
    """One stage for one model: its configuration, inputs, output folder and progress."""

    def __init__(self, args, stage: str, settings: dict, inputs: dict[str, tuple[str, ...]], data: tuple[str, ...] = ("labeled",), **options):
        if args.batch_size < 1:
            raise SystemExit("--batch-size must be at least 1")
        self.model, self.settings, self.batch_size = args.model, settings, args.batch_size
        self.config, self.model_path = prepared_model(args.runs, args.model)
        self.quick = getattr(args, "quick", False)
        self.root = args.runs / "quick" if self.quick else args.runs
        self.data = {name: args.data / name for name in data}
        hashes = {name: file_hashes(folder, DATA_FILES) for name, folder in self.data.items()}
        self.inputs = {name: self.checked_input(name, hashes) for name in inputs}
        self.out = self.root / stage / args.model
        self.out.mkdir(parents=True, exist_ok=True)
        start_or_resume(self.out / "run_config.json", {
            "stage": stage, "model": args.model, "config": self.config, "settings": settings, "options": options, "data": hashes,
            "inputs": {name: file_hashes(self.inputs[name], files) for name, files in inputs.items()},
            "batch_size": args.batch_size, "code": source_hashes()})
        self.progress = Progress(self.out)
        if is_complete(self.out):
            print(json.dumps({"stage": stage, "model": args.model, "status": "already complete"}), flush=True)
            raise SystemExit(0)

    def checked_input(self, stage: str, data: dict) -> Path:
        """The folder of an earlier stage, complete and run with the same model settings and data."""
        folder = self.root / stage / self.model
        if not is_complete(folder):
            raise SystemExit(f"Stage {stage} is not complete for {self.model}; run it first")
        earlier = read_json(folder / "run_config.json")
        if settings_hash(earlier["config"]) != settings_hash(self.config) or any(earlier["data"].get(name, value) != value for name, value in data.items()):
            raise SystemExit(f"Stage {stage} used other model settings or other data")
        return folder

    def families(self, data: str = "labeled") -> dict[str, dict]:
        return {f["family_id"]: f for f in read_jsonl(self.data[data] / "families.jsonl")}

    def images(self, data: str = "labeled") -> list[dict]:
        return read_jsonl(self.data[data] / "images.jsonl")

    def load(self, backend_class):
        """The model on the GPU; its versions and preprocessing go into model.json."""
        backend = backend_class(self.config, self.model_path)
        write_json(self.out / "model.json", backend.info)
        return backend

    def finish(self, summary: dict, done: int) -> None:
        write_json(self.out / "summary.json", {"status": "complete", "model": self.model, **summary})
        self.progress("complete", "done", done, done)

    @contextmanager
    def recorded(self):
        """Notes a failure in progress.json before passing it on."""
        try:
            yield
        except BaseException as error:
            self.progress("failed", error=f"{type(error).__name__}: {error}")
            raise


def generation_items(records: list[dict], data: Path) -> list[tuple[str, dict]]:
    return [(r["id"], {"id": r["id"], "path": data / r["image_path"] if has_image(r["turns"]) else None, "turns": r["turns"],
                       "user_text": joined(r["turns"]), "prefix": r["assistant_prefix"], "meta": {}}) for r in records]


def generation_check(backend, items: list, outputs: dict, records: dict, limit: int, path: Path, count: int = 16) -> dict:
    """A few records again, one at a time: batching may change bfloat16 rounding, not the answers."""
    if path.exists():
        return read_json(path)
    identical = same_answer = 0
    sample = sorted(items)[:count]
    for key, item in sample:
        record = records[key]
        single = backend.generate_batch([item], limit)[0]["raw_text"]
        batched = outputs[key]["raw_text"]
        identical += single == batched
        answers = [extract_answer(record["assistant_prefix"] + text, record["task"], record["labels"])["answer"] for text in (single, batched)]
        same_answer += answers[0] == answers[1]
    report = {"items": len(sample), "identical_text": identical, "same_final_answer": same_answer}
    write_json(path, report)
    if same_answer < 0.75 * len(sample):
        raise ValueError(f"Batched and single generation disagree: {report}")
    return report
