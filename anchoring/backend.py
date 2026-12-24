"""Prompts whose reply starts with given text, and batched generation from them on one GPU."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path

from .files import by_length
from .models import load_processor


def user_turn(text: str) -> list[dict]:
    return [{"role": "user", "text": text, "image": True}]


def has_image(turns: list[dict]) -> bool:
    return any(turn.get("image") for turn in turns)


def joined(turns: list[dict]) -> str:
    return "\n".join(turn["text"] for turn in turns)


def modality_then_length(pair: tuple[str, dict]) -> tuple:
    """Batch order: prompts with a chart first, short before long."""
    return (not has_image(pair[1]["turns"]),) + by_length(pair)


def template_bos_is_doubled(processor) -> bool:
    """Gemma 3's chat template writes the BOS token and its tokenizer adds it again; one of them has to go."""
    tokenizer = processor.tokenizer
    return bool(getattr(tokenizer, "bos_token", None) and getattr(tokenizer, "add_bos_token", False)) and \
        tokenizer("a")["input_ids"][:1] == [tokenizer.bos_token_id]


def render_turns(processor, turns: list[dict], assistant_prefix: str = "") -> str:
    """The chat template over the turns, then the text the reply starts with. At most one turn carries the image."""
    if sum(bool(turn.get("image")) for turn in turns) > 1 or turns[-1]["role"] != "user":
        raise ValueError("Expected at most one image and a final user turn")
    messages = []
    for turn in turns:
        content = ([{"type": "image"}] if turn.get("image") else []) + [{"type": "text", "text": turn["text"]}]
        messages.append({"role": turn["role"], "content": content})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if template_bos_is_doubled(processor) and text.startswith(processor.tokenizer.bos_token):
        text = text[len(processor.tokenizer.bos_token):]
    return text + assistant_prefix


def render(processor, user_text: str, assistant_prefix: str = "") -> str:
    return render_turns(processor, user_turn(user_text), assistant_prefix)


def batch_images(model_type: str, images: list) -> list:
    return [[image] for image in images] if model_type == "gemma3" else list(images)


def prepare_continuation(processor, pixels, user_text: str, assistant_prefix: str, model_type: str):
    """Processor inputs for one image; refuses a prefix whose tokens would merge with the assistant header."""
    text = render(processor, user_text, assistant_prefix)
    inputs = processor(text=[text], images=batch_images(model_type, [pixels]), return_tensors="pt")
    return inputs, {"prefix_tokens": turn_prefix_tokens(processor, user_turn(user_text), assistant_prefix)}


def turn_prefix_tokens(processor, turns: list[dict], assistant_prefix: str) -> int:
    """Number of tokens in the prefix; an error if it changes the tokens before it."""
    if not assistant_prefix:
        return 0
    tokenizer = processor.tokenizer
    base = tokenizer(render_turns(processor, turns), add_special_tokens=False)["input_ids"]
    full = tokenizer(render_turns(processor, turns, assistant_prefix), add_special_tokens=False)["input_ids"]
    if full[:len(base)] != base or len(full) <= len(base):
        raise ValueError("Assistant prefix changes the tokenized prompt boundary")
    return len(full) - len(base)


def item_turns(item: dict) -> list[dict]:
    return item.get("turns") or user_turn(item["user_text"])


def by_modality(items: list[dict], run) -> list[dict]:
    """Image and text-only prompts never share a processor call; results keep item order."""
    groups = {}
    for index, item in enumerate(items):
        groups.setdefault(has_image(item_turns(item)), []).append(index)
    results = [None] * len(items)
    for indices in groups.values():
        for index, result in zip(indices, run([items[i] for i in indices]), strict=True):
            results[index] = result
    return results


def load_images(items: list[dict]) -> list | None:
    from PIL import Image
    if not has_image(item_turns(items[0])):
        return None
    images = []
    for item in items:
        with Image.open(item["path"]) as source:
            images.append(source.convert("RGB"))
    return images


def right_padded(mask: list[list[int]]) -> bool:
    return all(row and row[0] == 1 and all(a >= b for a, b in zip(row, row[1:])) for row in mask)


def right_padded_inputs(processor, texts: list[str], images):
    """A right-padded batch. InternVL's processor ignores tokenizer.padding_side, so the side is also passed per call and checked."""
    tokenizer = processor.tokenizer
    side, tokenizer.padding_side = tokenizer.padding_side, "right"
    try:
        inputs = processor(text=texts, images=images, padding=True, padding_side="right", return_tensors="pt")
    finally:
        tokenizer.padding_side = side
    if not right_padded(inputs["attention_mask"].tolist()):
        raise ValueError("This batch must be right-padded")
    return inputs


def batch_seed(seed: int, ids: list[str]) -> int:
    """Sampling seed fixed by the batch's contents, so a resumed run redraws the same batch identically."""
    return int(hashlib.sha256(f"{seed}:{','.join(ids)}".encode()).hexdigest()[:8], 16)


def processed_pixels(inputs, processor) -> int:
    """Image pixels that reach the vision encoder, summed over tiles and views."""
    if "image_grid_thw" in inputs:
        grid, patch = inputs["image_grid_thw"][0].tolist(), processor.image_processor.patch_size
        return grid[1] * patch * grid[2] * patch
    shape = tuple(inputs["pixel_values"].shape)
    if len(shape) < 4 or shape[-3] != 3:
        raise ValueError("Unexpected image tensor layout")
    return math.prod(shape[:-3]) * shape[-2] * shape[-1]


def candidate_tails(first: list[int], second: list[int]) -> tuple[int, int, int]:
    """Two tokenizations sharing one context: where they diverge, and both lengths."""
    shared = 0
    for a, b in zip(first, second):
        if a != b:
            break
        shared += 1
    if shared in (len(first), len(second)):
        raise ValueError("One candidate's tokens are a prefix of the other's")
    return shared, len(first), len(second)


class Backend:
    """One pinned checkpoint in bfloat16 on the single visible GPU."""

    def __init__(self, config: dict, model_path: str):
        import torch
        import transformers
        if torch.cuda.device_count() != 1:
            raise SystemExit("Exactly one GPU must be visible: use --gpu with run.py, or set CUDA_VISIBLE_DEVICES")
        self.torch, self.config, self.model_path = torch, config, model_path
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        entry = config["model"]
        settings = transformers.AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        if settings.model_type != entry["model_type"] or settings.architectures != [entry["architecture"]]:
            raise ValueError("The downloaded model has another architecture than configs/models.json")
        self.processor = load_processor(config, model_path)
        self.model = getattr(transformers, entry["architecture"]).from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation=config["attention"])
        self.model.eval()
        self.device = torch.device("cuda:0")
        self.info = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__,
                     "model_id": entry["model_id"], "revision": entry["revision"], "dtype": str(next(self.model.parameters()).dtype),
                     "attention": config["attention"], "image_processor": self.processor.image_processor.to_dict()}
        print(json.dumps({"model_loaded": self.info}), flush=True)

    def to_device(self, inputs) -> dict:
        """Pixels in the weights' bfloat16; token ids and masks stay integers."""
        torch, moved = self.torch, {}
        for name, value in inputs.items():
            if not torch.is_tensor(value):
                moved[name] = value
            elif torch.is_floating_point(value):
                moved[name] = value.to(device=self.device, dtype=torch.bfloat16)
            else:
                moved[name] = value.to(self.device)
        return moved

    def generate_from(self, image_path: Path, user_text: str, assistant_prefix: str, limit: int) -> dict:
        """Greedy generation for one image and one user turn, without batching."""
        from PIL import Image
        torch = self.torch
        with Image.open(image_path) as source:
            pixels = source.convert("RGB")
        torch.cuda.synchronize()
        start = time.monotonic()
        inputs, info = prepare_continuation(self.processor, pixels, user_text, assistant_prefix, self.config["model"]["model_type"])
        info.update(input_tokens=int(inputs["input_ids"].shape[-1]), processed_image_pixels=processed_pixels(inputs, self.processor))
        device_inputs = self.to_device(inputs)
        with torch.inference_mode():
            output = self.model.generate(**device_inputs, do_sample=False, max_new_tokens=limit, use_cache=True)
        tokens = output[0, device_inputs["input_ids"].shape[-1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        raw = self.processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        torch.cuda.synchronize()
        return {"raw_text": raw, "new_tokens": len(tokens), "truncated": len(tokens) >= limit and tokens[-1] not in eos,
                "seconds": time.monotonic() - start, "preprocessing": info, "peak_allocated_bytes": torch.cuda.max_memory_allocated(0)}

    def in_batches(self, items: list[dict], run) -> list[dict]:
        """`run` on the items, results in item order; a batch that runs out of memory is split in half."""
        try:
            return by_modality(items, run)
        except self.torch.cuda.OutOfMemoryError:
            if len(items) == 1:
                raise
        # Outside the except block: the exception still holds the failed attempt's memory inside it.
        self.torch.cuda.empty_cache()
        half = len(items) // 2
        return self.in_batches(items[:half], run) + self.in_batches(items[half:], run)

    def generate_batch(self, items: list[dict], limit: int, sampling: dict | None = None) -> list[dict]:
        """Left-padded batches, greedy unless `sampling` is given."""
        return self.in_batches(items, lambda group: self._generate_batch(group, limit, sampling))

    def _generate_batch(self, items: list[dict], limit: int, sampling: dict | None = None) -> list[dict]:
        torch, processor = self.torch, self.processor
        model_type = self.config["model"]["model_type"]
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id is None:
            raise ValueError("Batched generation needs a pad token")
        images = load_images(items)
        torch.cuda.synchronize()
        start = time.monotonic()
        counts = [turn_prefix_tokens(processor, item_turns(item), item["prefix"]) for item in items]
        texts = [render_turns(processor, item_turns(item), item["prefix"]) for item in items]
        side, tokenizer.padding_side = tokenizer.padding_side, "left"
        try:
            inputs = processor(text=texts, images=None if images is None else batch_images(model_type, images), padding=True, return_tensors="pt")
        finally:
            tokenizer.padding_side = side
        device_inputs = self.to_device(inputs)
        decoding = {"do_sample": False}
        if sampling is not None:
            # top_k=0 and top_p=1 switch off any truncation in the model's own generation_config.
            torch.manual_seed(batch_seed(sampling["seed"], [item["id"] for item in items]))
            decoding = {"do_sample": True, "temperature": sampling["temperature"], "top_p": sampling["top_p"], "top_k": sampling["top_k"]}
        with torch.inference_mode():
            output = self.model.generate(**device_inputs, **decoding, max_new_tokens=limit, use_cache=True, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        seconds = (time.monotonic() - start) / len(items)
        peak = torch.cuda.max_memory_allocated(0)
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        width = device_inputs["input_ids"].shape[-1]
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        results = []
        for row, count, length, pixels in zip(output, counts, lengths, images or [None] * len(items)):
            info = {"prefix_tokens": count, "input_tokens": int(length), "image": pixels is not None}
            if pixels is not None:
                info.update(source_width=pixels.size[0], source_height=pixels.size[1])
            tokens = row[width:].tolist()
            end = next((i + 1 for i, token in enumerate(tokens) if token in eos), None)
            tokens = tokens if end is None else tokens[:end]
            raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            results.append({"raw_text": raw, "new_tokens": len(tokens), "truncated": end is None and len(tokens) >= limit,
                            "seconds": seconds, "preprocessing": info, "peak_allocated_bytes": peak, "batch_size": len(items)})
        return results

    head_check = None

    def score_batch(self, items: list[dict]) -> list[dict]:
        """Summed log-probability of each item's two candidates after its prompt and prefix."""
        if self.head_check is None:
            fast, full = self._score_batch(items[:1]), self._score_batch(items[:1], full_logits=True)
            gap = max(abs(a - b) for a, b in zip(fast[0]["logprobs"], full[0]["logprobs"]))
            self.head_check = {"max_abs_difference": gap, "item": items[0]["id"]}
            print(json.dumps({"head_check": self.head_check}), flush=True)
            if gap > 0.1:
                raise ValueError("Tail-only scoring disagrees with the full forward pass")
        return self.in_batches(items, self._score_batch)

    def _score_batch(self, items: list[dict], full_logits: bool = False) -> list[dict]:
        torch, processor = self.torch, self.processor
        model_type = self.config["model"]["model_type"]
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id is None:
            raise ValueError("Batched scoring needs a pad token")
        if any(len(item["candidates"]) != 2 for item in items):
            raise ValueError("Each item compares exactly two candidates")
        pixels = load_images(items)
        texts = [render_turns(processor, item_turns(item), item["prefix"] + candidate) for item in items for candidate in item["candidates"]]
        images = None if pixels is None else batch_images(model_type, [image for image in pixels for _ in range(2)])
        torch.cuda.synchronize()
        start = time.monotonic()
        inputs = right_padded_inputs(processor, texts, images)
        ids, lengths = inputs["input_ids"], inputs["attention_mask"].sum(dim=1).tolist()
        rows, positions, targets, owners, tails = [], [], [], [], []
        for index in range(len(items)):
            first, second = 2 * index, 2 * index + 1
            shared, _, _ = candidate_tails(ids[first, :lengths[first]].tolist(), ids[second, :lengths[second]].tolist())
            tails.append(shared)
            for row in (first, second):
                for position in range(shared, lengths[row]):
                    rows.append(row)
                    positions.append(position - 1)
                    targets.append(int(ids[row, position]))
                    owners.append(row)
        device_inputs = self.to_device(inputs)
        row_index = torch.tensor(rows, device=self.device)
        position_index = torch.tensor(positions, device=self.device)
        with torch.inference_mode():
            if full_logits:
                logits = self.model(**device_inputs, use_cache=False).logits[row_index, position_index]
            else:
                hidden = self.model.model(**device_inputs, use_cache=False).last_hidden_state
                logits = self.model.get_output_embeddings()(hidden[row_index, position_index])
            chosen = torch.log_softmax(logits.float(), dim=-1)[torch.arange(len(targets), device=self.device), torch.tensor(targets, device=self.device)]
        torch.cuda.synchronize()
        seconds = (time.monotonic() - start) / len(items)
        sums, counts = [0.0] * len(texts), [0] * len(texts)
        for owner, value in zip(owners, chosen.tolist()):
            sums[owner] += value
            counts[owner] += 1
        return [{"logprobs": [sums[2 * i], sums[2 * i + 1]], "tail_tokens": [counts[2 * i], counts[2 * i + 1]],
                 "shared_tokens": tails[i], "seconds": seconds, "batch_size": len(items)} for i in range(len(items))]
