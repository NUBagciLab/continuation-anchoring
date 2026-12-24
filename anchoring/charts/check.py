"""Check the chart data: family counts, the two changed values, gold answers, and every image file.

    python -m anchoring.charts.check
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

from ..files import CONFIGS, ROOT, read_jsonl, sha256
from .sampling import gold_answer


def check_folder(folder: Path, labeled: bool) -> list[str]:
    config = json.loads((CONFIGS / "charts.json").read_text())
    families = {f["family_id"]: f for f in read_jsonl(folder / "families.jsonl")}
    images = read_jsonl(folder / "images.jsonl")
    errors = []
    expected = {(chart, task): n for chart, tasks in config["families"].items() for task, n in tasks.items()}
    if Counter((f["chart_type"], f["task"]) for f in families.values()) != expected:
        errors.append("wrong number of families in a chart type and question type")
    for name, family in families.items():
        first, second = family["values"]
        if sum(first[label] != second[label] for label in family["labels"]) != 2 or sum(first.values()) != 100 or sum(second.values()) != 100:
            errors.append(f"{name}: the two charts must differ in two values and each sum to 100")
        if family["references"][0] == family["references"][1]:
            errors.append(f"{name}: the two charts have the same answer")
        for values, answer in zip(family["values"], family["references"], strict=True):
            if gold_answer(family["task"], values, family["parameters"]) != answer:
                errors.append(f"{name}: wrong gold answer")
    if sorted((r["family_id"], r["view_index"]) for r in images) != sorted((name, view) for name in families for view in (0, 1)):
        errors.append("images.jsonl must list two images per family")
    for row in images:
        path = folder / row["path"]
        if row["values"] != families[row["family_id"]]["values"][row["view_index"]] or row["labeled"] != labeled:
            errors.append(f"{row['path']}: values or labeled flag differ from the family")
        if not path.is_file() or sha256(path) != row["sha256"]:
            errors.append(f"{row['path']}: missing or changed file")
        elif struct.unpack(">II", path.read_bytes()[16:24]) != (1200, 900):
            errors.append(f"{row['path']}: not 1200 x 900")
        printed = {f"{value}%" for value in row["values"].values()} & {region["text"] for region in row["text_regions"]}
        if labeled != bool(printed):
            errors.append(f"{row['path']}: printed values do not match the labeled flag")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    errors = [f"{name}: {e}" for name, labeled in (("labeled", True), ("unlabeled", False)) for e in check_folder(args.data / name, labeled)]
    print("\n".join(errors[:20]) if errors else "500 families, 1,000 labeled and 1,000 unlabeled charts: all checks passed")
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
