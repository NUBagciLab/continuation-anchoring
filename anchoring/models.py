"""The nine checkpoints: pinned revisions, image preprocessing, and the settings of a run."""
from __future__ import annotations

from pathlib import Path

from .files import CONFIGS, read_json, settings_hash


def model_slugs() -> list[str]:
    return [entry["slug"] for entry in read_json(CONFIGS / "models.json")["models"]]


def draft_settings() -> dict:
    """The question prompt, token limits and seed behind every model's own drafts."""
    return read_json(CONFIGS / "drafts.json")


def model_config(slug: str) -> dict:
    """Everything that decides what a model generates: its registry entry, decoding settings and prompts."""
    registry = read_json(CONFIGS / "models.json")
    entry = next((e for e in registry["models"] if e["slug"] == slug), None)
    if entry is None:
        raise SystemExit(f"Unknown model {slug}; choose from {', '.join(model_slugs())}")
    return {**registry["inference"], "model": entry, "drafts": draft_settings()}


def configure_images(processor, config: dict) -> None:
    """Each model family's own image preprocessing, set so that no chart is shrunk below readable size."""
    image, model = processor.image_processor, config["model"]
    if model["images"] == "qwen":
        image.size = {"longest_edge": config["image_max_pixels"], "shortest_edge": config["image_min_pixels"]}
        if model["model_type"] == "qwen2_5_vl":
            image.min_pixels = config["image_min_pixels"]
            image.max_pixels = config["image_max_pixels"]
    elif model["images"] == "internvl":
        image.crop_to_patches = True
        image.min_patches = 1
        image.max_patches = model["max_patches"]
    elif model["images"] == "gemma":
        # One 896x896 view per image; pan-and-scan crops stay off.
        image.do_pan_and_scan = False
    elif model["images"] == "pixtral":
        # One native-resolution view; the vision encoder's rotary table stops at 1024 px (64 patches) per side.
        image.size = {"longest_edge": model["longest_edge"]}
        # The tokenizer ships <pad> without naming it the pad token.
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = "<pad>"
    else:
        raise ValueError(f"Unknown image preprocessing: {model['images']}")


def load_processor(config: dict, model_path: str | Path):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, use_fast=config["model"]["use_fast"])
    configure_images(processor, config)
    return processor


def prepared_model(runs: Path, slug: str) -> tuple[dict, str]:
    """The model's configuration and the local snapshot that the prepare stage checked with it."""
    config = model_config(slug)
    path = runs / "setup" / slug / "ready.json"
    if not path.exists():
        raise SystemExit(f"{slug} is not prepared; run: python run.py prepare --models {slug}")
    ready = read_json(path)
    if ready["config_hash"] != settings_hash(config):
        raise SystemExit(f"The settings of {slug} changed since it was prepared; run the prepare stage again")
    return config, ready["model_path"]
