"""Hidden states at chosen prompt positions, for every decoder layer, and the log-probabilities of a draft's values.

State 0 is the input to the first decoder layer; state i is the output of layer i, before the final norm.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .backend import (Backend, batch_images, has_image, joined, load_images, modality_then_length, render_turns,
                      right_padded_inputs)
from .drafts import observation_lines
from .files import Progress, read_json, write_json


def locate(tokenizer, text: str, item: dict) -> dict:
    """Token positions counted from the end of the prompt; everything after the image tokenizes the same inside the processor."""
    draft = item["draft"].strip()
    if text.count(draft) != 1:
        raise ValueError(f"Draft occurs {text.count(draft)} times in the rendered prompt: {item['key']}")
    start = text.index(draft) - (len(item["draft"]) - len(item["draft"].lstrip()))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = encoded["input_ids"], encoded["offset_mapping"]
    tails, tokens = [], []
    for offset in item["value_chars"]:
        char = start + offset
        if not item["draft"][offset].isdigit() or text[char] != item["draft"][offset]:
            raise ValueError(f"Value offset does not land on a digit: {item['key']}")
        index = next((i for i, (a, b) in enumerate(spans) if a <= char < b), None)
        if index is None:
            raise ValueError(f"No token covers the edited value: {item['key']}")
        tails.append(len(ids) - index)
        tokens.append(tokenizer.decode([ids[index]]))
    return {"value_tails": tails, "end_tail": 1, "text_tokens": len(ids), "value_tokens": tokens, "tail_ids": ids[-max(tails):]}


def value_tails(tokenizer, text: str, draft: str, labels: list[str], parsed: str | None = None) -> tuple[list[list[int]], list[int]]:
    """Per period, the tokens of its first listed value counted from the end of the prompt, and the tail ids to check.

    `parsed` is the draft as the parser should read it, if that differs from the draft; character offsets must agree.
    """
    start = text.index(draft.strip()) - (len(draft) - len(draft.lstrip()))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = encoded["input_ids"], encoded["offset_mapping"]
    found = observation_lines(parsed or draft, labels)
    tails = []
    for label in labels:
        if not found[label]:
            raise ValueError(f"no listed value for {label}")
        row = found[label][0]
        first, last = start + row["value_start"], start + row["value_end"]
        if text[first:last] != row["value_text"]:
            raise ValueError(f"value text moved for {label}")
        covering = [i for i, (a, b) in enumerate(spans) if a < last and b > first]
        if not covering:
            raise ValueError(f"no tokens cover {label}")
        tails.append([len(ids) - i for i in covering])
    longest = max(t for group in tails for t in group) + 1
    return tails, ids[-longest:]


def offset_tokenizer(processor, model_path: str):
    """The processor's tokenizer if it gives character offsets, else the fast tokenizer from the same files.

    Token ids are compared with the processor's either way.
    """
    if getattr(processor.tokenizer, "is_fast", False):
        return processor.tokenizer
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, use_fast=True)


def extraction_items(backend, items: list[dict], data: Path) -> list[tuple[str, dict]]:
    """The probe items with their value tokens located, ready for `hidden_batch`."""
    tokenizer, prepared = offset_tokenizer(backend.processor, backend.model_path), []
    for item in items:
        info = locate(tokenizer, render_turns(backend.processor, item["turns"], item["prefix"]), item)
        prepared.append((item["key"], {"id": item["key"], "path": data / item["image_path"] if has_image(item["turns"]) else None,
                                       "turns": item["turns"], "user_text": joined(item["turns"]), "prefix": item["prefix"],
                                       "value_tails": info["value_tails"], "tail_ids": info["tail_ids"]}))
    return prepared


class HiddenBackend(Backend):
    """Forward passes that keep the hidden states at the requested positions only."""

    def __init__(self, config: dict, model_path: str):
        super().__init__(config, model_path)
        self.layer_info = self.setup_hooks()
        self.info.update(self.layer_info)

    def setup_hooks(self) -> dict:
        torch = self.torch
        config = self.model.config
        text = getattr(config, "text_config", None) or getattr(config, "llm_config", None) or config
        count = text.num_hidden_layers
        found = [m for _, m in self.model.named_modules()
                 if isinstance(m, torch.nn.ModuleList) and len(m) == count and type(m[0]).__name__.endswith("DecoderLayer")]
        if len(found) != 1:
            raise ValueError(f"Expected one stack of {count} decoder layers, found {len(found)}")
        self.layers, self.captured, self.gather = found[0], [], None
        self.layers[0].register_forward_pre_hook(lambda module, args, kwargs: self.keep(args[0] if args else kwargs["hidden_states"]), with_kwargs=True)
        for state, layer in enumerate(self.layers, start=1):
            layer.register_forward_hook(lambda module, args, output, state=state: self.after_layer(state, output))
        return {"decoder_layers": count, "hidden_size": text.hidden_size, "states": count + 1, "layer_class": type(self.layers[0]).__name__}

    def keep(self, hidden) -> None:
        if self.gather is not None:
            rows, columns = self.gather
            self.captured.append(hidden[rows, columns].float())

    def after_layer(self, state: int, output):
        self.keep(output[0] if isinstance(output, tuple) else output)

    @contextmanager
    def capturing(self, rows: list[int], columns: list[int]):
        """Within this block the hooks collect the states at these (row, token) positions."""
        self.gather = (self.torch.tensor(rows, device=self.device), self.torch.tensor(columns, device=self.device))
        self.captured = []
        try:
            yield
        finally:
            self.captured, self.gather = [], None

    def captured_states(self):
        """[states, positions, hidden] from the last forward pass."""
        states = self.torch.stack(self.captured)
        if states.shape[0] != len(self.layers) + 1:
            raise ValueError(f"Captured {states.shape[0]} states for {len(self.layers)} layers")
        return states

    def stored(self, states):
        """As a numpy array in the model's feature type: float16, or float32 for Gemma 3 and Pixtral, whose states exceed it."""
        array = states.cpu().numpy()
        dtype = np.dtype(self.config["model"]["feature_dtype"])
        if not np.isfinite(array).all() or (dtype == np.float16 and np.abs(array).max() >= 65000):
            raise ValueError(f"Hidden states do not fit {dtype}")
        return array.astype(dtype)

    def hidden_batch(self, items: list[dict]) -> list[dict]:
        """Per item, every state at the last prompt token (`end`) and averaged over the edited values (`value`)."""
        return self.in_batches(items, self._hidden_batch)

    def _hidden_batch(self, items: list[dict]) -> list[dict]:
        torch, processor = self.torch, self.processor
        texts = [render_turns(processor, item["turns"], item["prefix"]) for item in items]
        pixels = load_images(items)
        inputs = right_padded_inputs(processor, texts, None if pixels is None else batch_images(self.config["model"]["model_type"], pixels))
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        rows, columns, owners = [], [], []
        for row, (item, length) in enumerate(zip(items, lengths)):
            tail = item["tail_ids"]
            if inputs["input_ids"][row, length - len(tail):length].tolist() != tail:
                raise ValueError(f"Processor tokens differ from the located text tokens: {item['id']}")
            for tail_length in item["value_tails"]:
                rows.append(row)
                columns.append(length - tail_length)
                owners.append(row)
        ends = len(rows)
        rows += list(range(len(items)))
        columns += [length - 1 for length in lengths]
        device_inputs = self.to_device(inputs)
        with torch.inference_mode(), self.capturing(rows, columns):
            self.model.model(**device_inputs, use_cache=False)
            states = self.captured_states()
        owner = torch.tensor(owners, device=states.device)
        counts = torch.bincount(owner, minlength=len(items)).to(states.dtype)
        value = torch.zeros(states.shape[0], len(items), states.shape[-1], dtype=states.dtype, device=states.device)
        value.index_add_(1, owner, states[:, :ends])
        value /= counts[None, :, None]
        end = states[:, ends:]
        value, end = self.stored(value), self.stored(end)
        return [{"value": value[:, i], "end": end[:, i]} for i in range(len(items))]


class ValueBackend(HiddenBackend):
    """Hidden states at the last prompt token, and the log-probability the model gives to the values in the draft."""

    def value_batch(self, items: list[dict]) -> list[dict]:
        """Per item: `end` (every state) and, per period in `digit_tails`, the summed log-probability of the value's tokens,
        the entropy before its first token, and whether every token was the model's top choice."""
        return self.in_batches(items, self._value_batch)

    def _value_batch(self, items: list[dict]) -> list[dict]:
        torch, processor = self.torch, self.processor
        texts = [render_turns(processor, item["turns"], item["prefix"]) for item in items]
        pixels = load_images(items)
        inputs = right_padded_inputs(processor, texts, None if pixels is None else batch_images(self.config["model"]["model_type"], pixels))
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        rows, predict, target, owner = [], [], [], []
        for row, (item, length) in enumerate(zip(items, lengths)):
            if inputs["input_ids"][row, length - len(item["tail_ids"]):length].tolist() != item["tail_ids"]:
                raise ValueError(f"Processor tokens differ from the located text tokens: {item['id']}")
            for label_index, group in enumerate(item["digit_tails"]):
                for tail in group:
                    rows.append(row)
                    predict.append(length - tail - 1)
                    target.append(int(inputs["input_ids"][row, length - tail]))
                    owner.append((row, label_index))
        device_inputs = self.to_device(inputs)
        with torch.inference_mode(), self.capturing(list(range(len(items))), [length - 1 for length in lengths]):
            output = self.model.model(**device_inputs, use_cache=False)
            hidden = output.last_hidden_state[torch.tensor(rows, device=self.device), torch.tensor(predict, device=self.device)]
            logits = self.model.lm_head(hidden).float()
            cap = getattr(self.model.config.get_text_config(), "final_logit_softcapping", None)
            if cap:
                logits = torch.tanh(logits / cap) * cap
            logp = torch.log_softmax(logits, -1)
            ids = torch.tensor(target, device=self.device)
            token_logp = logp[torch.arange(len(ids), device=self.device), ids]
            entropy = -(logp.exp() * logp).sum(-1)
            top = logits.argmax(-1) == ids
            states = self.captured_states()
        per = [[{"logp": 0.0, "first_entropy": None, "top": True} for _ in item["digit_tails"]] for item in items]
        for (row, label), lp, ent, hit in zip(owner, token_logp.tolist(), entropy.tolist(), top.tolist()):
            cell = per[row][label]
            cell["logp"] += lp
            if cell["first_entropy"] is None:
                cell["first_entropy"] = ent
            cell["top"] = cell["top"] and hit
        end = self.stored(states)
        return [{"end": end[:, i], "values": per[i]} for i in range(len(items))]


def forward_in_length_order(backend: ValueBackend, items: list[dict], batch_size: int, progress: Progress, phase: str) -> list[dict]:
    """`value_batch` on every item, short prompts first; results in item order."""
    order = sorted(range(len(items)), key=lambda n: len(items[n]["prefix"]))
    results = [None] * len(items)
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        for n, result in zip(chunk, backend.value_batch([items[n] for n in chunk])):
            results[n] = result
        progress("running", phase, start + len(chunk), len(order))
    return results


def extract(backend: HiddenBackend, items: list[tuple[str, dict]], batch_size: int, progress: Progress) -> dict[str, dict]:
    """Hidden states of every item, in memory (up to about 13 GB for an 8B model)."""
    pending, features = sorted(items, key=modality_then_length), {}
    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        features.update(zip((key for key, _ in chunk), backend.hidden_batch([item for _, item in chunk]), strict=True))
        if start // 256 != (start + batch_size) // 256:
            progress("running", "hidden states", len(features), len(items))
    return features


def loader(features: dict[str, dict], items: list[dict]):
    """(position, state) -> [items, hidden] in item order."""
    return lambda position, state: np.stack([features[item["key"]][position][state] for item in items])


def batch_check(backend: HiddenBackend, items: list[tuple[str, dict]], features: dict, count: int, threshold: float, out: Path) -> dict:
    """A few image items again, one at a time: batching may change bfloat16 rounding and nothing else."""
    path = out / "batch_check.json"
    if path.exists():
        return read_json(path)
    worst = {}
    sample = sorted(pair for pair in items if pair[1]["path"] is not None)[:count]
    for key, item in sample:
        single = backend.hidden_batch([item])[0]
        for position, stored in features[key].items():
            a, b = single[position].astype(np.float64), stored.astype(np.float64)
            cosine = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
            worst[position] = min(worst.get(position, 1.0), float(cosine.min()))
    report = {"items": len(sample), "min_cosine_by_position": worst, "threshold": threshold}
    write_json(path, report)
    if any(value < threshold for value in worst.values()):
        raise ValueError(f"Batched and single hidden states disagree: {report}")
    return report
