"""What the analysis scripts share: arguments, a stage's files, and family-bootstrap intervals."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anchoring.files import is_complete, read_json, read_jsonl, write_json  # noqa: E402

NAMES = {entry["slug"]: entry["name"] for entry in read_json(ROOT / "configs/models.json")["models"]}
ALL = list(NAMES)
QWEN = [m for m in ALL if m not in ("gemma-3-4b", "pixtral-12b")]
WITH_PIXTRAL = QWEN + ["pixtral-12b"]
# The checkpoints of the natural-misreading study.
NATURAL = ["qwen3-vl-4b", "qwen3-vl-8b", "qwen2.5-vl-7b"]
SAMPLES, SEED = 1000, 20261108


def interval(values) -> list[float]:
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def stage_file(runs: Path, stage: str, model: str, name: str) -> Path:
    """A file of a completed stage."""
    folder = runs / stage / model
    if not is_complete(folder) or not (folder / name).exists():
        raise SystemExit(f"Missing {folder / name}: run the {stage} stage for {model} first")
    return folder / name


def run(script: str, description: str, models: list[str], report) -> None:
    """Command line of a script: `report(runs, model)` for each model, saved to <runs>/analysis/<script>.json."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--models", nargs="+", default=models, choices=models, metavar="MODEL")
    args = parser.parse_args()
    out = args.runs / "analysis" / f"{script}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {model: report(args.runs, model) for model in args.models})
    print(f"Wrote {out}")
