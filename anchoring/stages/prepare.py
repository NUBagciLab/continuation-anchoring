"""Download the pinned checkpoints and check, on the CPU, that a reply can start with given text.

For each model and one chart per question type: the prompt with a prefix must have the tokens of the prompt without it, then
the prefix, and the chart must reach the vision encoder at readable size. Needs no GPU.

    python run.py prepare --models qwen3-vl-4b
"""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from ..backend import prepare_continuation, processed_pixels, render
from ..drafts import trace_prompt
from ..files import ROOT, read_jsonl, settings_hash, write_json
from ..models import load_processor, model_config, model_slugs
from . import quick_families

WEIGHT_FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]


def one_family_per_task(families: list[dict]) -> list[dict]:
    by_id, chosen = {f["family_id"]: f for f in families}, {}
    for family_id in quick_families(families):
        chosen.setdefault(by_id[family_id]["task"], by_id[family_id])
    return list(chosen.values())


def check_family(processor, config: dict, family: dict, image_path: Path) -> dict:
    from PIL import Image
    prompt = trace_prompt(family["question"], config["drafts"])
    with Image.open(image_path) as source:
        pixels = source.convert("RGB")
    model_type = config["model"]["model_type"]
    plain, _ = prepare_continuation(processor, pixels, prompt, "", model_type)
    prefix = "".join(f"{label}: {value}%\n" for label, value in family["values"][0].items())
    extended, info = prepare_continuation(processor, pixels, prompt, prefix, model_type)
    before, after = plain["input_ids"][0].tolist(), extended["input_ids"][0].tolist()
    if after[:len(before)] != before or len(after) != len(before) + info["prefix_tokens"]:
        raise ValueError("The prefix changes the prompt before it")
    size = processed_pixels(plain, processor)
    if size < config["model"]["min_image_pixels"]:
        raise ValueError(f"The chart is reduced to {size} pixels")
    return {"family_id": family["family_id"], "input_tokens": len(before), "processed_image_pixels": size,
            "prefix_tokens": info["prefix_tokens"], "end_of_prompt": render(processor, prompt)[-60:]}


def prepare(slug: str, families: list[dict], images: dict, data: Path) -> dict:
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig
    config = model_config(slug)
    entry = config["model"]
    snapshot = Path(snapshot_download(entry["model_id"], revision=entry["revision"], allow_patterns=WEIGHT_FILES))
    if snapshot.name != entry["revision"]:
        raise ValueError("Another revision was downloaded")
    settings = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if settings.model_type != entry["model_type"] or settings.architectures != [entry["architecture"]]:
        raise ValueError("The downloaded model has another architecture than configs/models.json")
    processor = load_processor(config, snapshot)
    checks = [check_family(processor, config, family, data / images[(family["family_id"], 0)]["path"]) for family in families]
    return {"model_id": entry["model_id"], "revision": entry["revision"], "model_path": str(snapshot),
            "config_hash": settings_hash(config), "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=model_slugs(), choices=model_slugs(), metavar="MODEL")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    data = args.data / "labeled"
    families = one_family_per_task(read_jsonl(data / "families.jsonl"))
    images = {(r["family_id"], r["view_index"]): r for r in read_jsonl(data / "images.jsonl")}
    failed = []
    for slug in args.models:
        try:
            ready = prepare(slug, families, images, data)
        except Exception:
            traceback.print_exc()
            failed.append(slug)
            continue
        folder = args.runs / "setup" / slug
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "ready.json", ready)
        print(json.dumps({"ready": slug, "checks": ready["checks"]}), flush=True)
    if failed:
        raise SystemExit(f"Not prepared: {', '.join(failed)}")


if __name__ == "__main__":
    main()
