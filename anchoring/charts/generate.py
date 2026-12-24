"""Generate the 500 chart families: 1,000 labeled charts and the same 1,000 charts without printed values.

The charts are already in data/. This writes them again, byte for byte the same with the versions in requirements.txt:

    python -m anchoring.charts.generate --out runs/data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..files import CONFIGS, write_jsonl
from .rendering import render
from .sampling import make_families

FOLDERS = {True: "labeled", False: "unlabeled"}


def image_id(seed: int, family_id: str, view: int, labeled: bool) -> str:
    """Fixed ids: the draft ids and the family subsets of the experiments are keyed to them."""
    key = f"{seed}:primary:{family_id}:{view}" if labeled else f"unlabeled:{family_id}:{view}"
    return hashlib.sha256(key.encode()).hexdigest()[:24]


def image_name(family: dict, view: int) -> str:
    return f"{family['family_id'].rsplit('-', 1)[1]}-{family['chart_type']}-{family['task']}-{'ab'[view]}.png"


def render_family(job: tuple[dict, int, str]) -> list[dict]:
    family, seed, out = job
    rows = []
    for labeled, folder in FOLDERS.items():
        for view in (0, 1):
            path = f"images/{image_name(family, view)}"
            info = render(family, view, Path(out) / folder / path, labeled)
            rows.append({"image_id": image_id(seed, family["family_id"], view, labeled), "family_id": family["family_id"], "view_index": view,
                         "path": path, "labeled": labeled, "values": family["values"][view], **info})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    config = json.loads((CONFIGS / "charts.json").read_text())
    families = make_families(config)
    jobs = [(family, config["seed"], str(args.out)) for family in families]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        images = [row for rows in pool.map(render_family, jobs, chunksize=10) for row in rows]
    for labeled, folder in FOLDERS.items():
        write_jsonl(args.out / folder / "families.jsonl", families)
        write_jsonl(args.out / folder / "images.jsonl", [row for row in images if row["labeled"] == labeled])
    print(f"{len(families)} families, {len(images)} images in {args.out}")


if __name__ == "__main__":
    main()
