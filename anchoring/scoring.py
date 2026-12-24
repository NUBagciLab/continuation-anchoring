"""Final answers, recovery and retention, and family-level bootstrap intervals."""
from __future__ import annotations

import random
import re
from collections import defaultdict

from .answers import canonical_answer, flexible_answer, strict_answer

TERMINAL_EQUATION = re.compile(r"=\s*(-?\d+(?:\.\d+)?)\s*%?\s*(?:percentage\s+points?|pp|points?)?\s*\.?\s*$", re.I)


def average(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def interval(values) -> list[float] | None:
    """95% percentile interval over bootstrap values; undefined resamples (None or NaN) are left out."""
    values = sorted(v for v in values if v is not None and v == v)
    if not values:
        return None
    return [values[int(len(values) * 0.025)], values[min(len(values) - 1, int(len(values) * 0.975))]]


def rounded_interval(values: list[float], digits: int = 4) -> list[float]:
    """The interval of the later-cuts, natural and unlabeled-chart results; each end is one draw below `interval`'s."""
    values = sorted(values)
    return [round(values[int(0.025 * (len(values) - 1))], digits), round(values[int(0.975 * (len(values) - 1))], digits)]


def extract_answer(text: str, task: str, labels: list[str]) -> dict:
    """The explicit final answer, or for numeric questions the result of a last line that ends in `= N`."""
    found = flexible_answer(text, task, labels)
    if found["answer"] is None and found["mode"] == "unresolved" and task in ("sum", "difference"):
        lines = [line for line in text.strip().replace("**", "").splitlines() if line.strip()]
        match = TERMINAL_EQUATION.search(lines[-1]) if lines else None
        if match:
            return {"answer": canonical_answer(match.group(1)), "mode": "terminal_equation"}
    return found


def score_rows(records: list[dict], outputs: dict[str, dict], trace_analyses: dict[str, dict]) -> list[dict]:
    """One row per draft: the final answer of the whole reply, and whether it is correct for the shown chart."""
    rows = []
    for record in records:
        output = outputs[record["id"]]
        # The assistant prefix is part of the model's reply; the user-turn copy is not.
        text = record["assistant_prefix"] + output["raw_text"]
        truncated = output.get("truncated", False)
        reference = canonical_answer(record["reference"])
        strict = strict_answer(text)
        tolerant = extract_answer(text, record["task"], record["labels"])
        rows.append({
            **{k: record[k] for k in ("id", "family_id", "task", "chart_type", "image_id", "image_view", "base_view", "placement", "error", "prefix_kind", "prefix_supported", "reference")},
            "final_answer": tolerant["answer"], "extraction_mode": tolerant["mode"], "truncated": truncated,
            "correct": tolerant["answer"] == reference and not truncated,
            "strict_correct": strict == reference and not truncated,
            "repeats_prefix_answer": tolerant["answer"] == canonical_answer(record["prefix_answer"]),
            "own_trace_correct": trace_analyses.get(record["image_id"], {}).get("answer_correct", False),
            "new_tokens": output.get("new_tokens"),
        })
    return rows


def _supported_success(rows: list[dict]) -> dict:
    return {(r["family_id"], r["image_id"], r["placement"], r["error"]): r["correct"] for r in rows if r["prefix_supported"]}


def cell_metrics(rows: list[dict], supported_success: dict) -> dict:
    """Recovery (contradicted drafts answered correctly), retention (supported ones) and checks."""
    good = [r for r in rows if r["prefix_supported"]]
    bad = [r for r in rows if not r["prefix_supported"]]
    capable = [r for r in bad if r["own_trace_correct"] and supported_success.get((r["family_id"], r["image_id"], r["placement"], r["error"]))]
    metrics = {
        "n": len(rows), "accuracy": average(r["correct"] for r in rows),
        "recovery": average(r["correct"] for r in bad), "retention": average(r["correct"] for r in good),
        "strict_recovery": average(r["strict_correct"] for r in bad), "strict_retention": average(r["strict_correct"] for r in good),
        "unsupported_prefix_answer_repeated": average(r["repeats_prefix_answer"] for r in bad),
        "unresolved_fraction": average(r["final_answer"] is None for r in rows),
        "truncations": sum(r["truncated"] for r in rows),
        "draft_induced": {"eligible": len(capable), "failures": sum(not r["correct"] for r in capable),
                          "rate": average(not r["correct"] for r in capable)},
    }
    pairs, families = defaultdict(list), defaultdict(list)
    for r in rows:
        pairs[(r["family_id"], r["prefix_kind"])].append(r["correct"])
        families[r["family_id"]].append(r["correct"])
    metrics["both_images_success"] = average(all(v) for v in pairs.values() if len(v) == 2)
    metrics["all_four_success"] = average(all(v) for v in families.values() if len(v) == 4)
    return metrics


def _rate(sampled: list[dict], key: tuple) -> float | None:
    hits = sum(family.get(key, (0, 0))[0] for family in sampled)
    total = sum(family.get(key, (0, 0))[1] for family in sampled)
    return hits / total if total else None


def family_bootstrap(rows: list[dict], cells: list[tuple], samples: int, seed: int) -> dict:
    """Resample whole families; recovery/retention intervals and assistant-minus-user differences."""
    per_family = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        counts = per_family[r["family_id"]][(r["placement"], r["error"], r["prefix_supported"])]
        counts[0] += r["correct"]
        counts[1] += 1
    families = [dict(v) for _, v in sorted(per_family.items())]
    if not families or not samples:
        return {}
    rng = random.Random(seed)
    draws = defaultdict(list)
    errors = sorted({error for _, error in cells})
    for _ in range(samples):
        sampled = rng.choices(families, k=len(families))
        for placement, error in cells:
            for supported, name in ((False, "recovery"), (True, "retention")):
                draws[f"{placement}/{error}/{name}"].append(_rate(sampled, (placement, error, supported)))
        for error in errors:
            for supported, name in ((False, "recovery"), (True, "retention")):
                left, right = _rate(sampled, ("assistant", error, supported)), _rate(sampled, ("user", error, supported))
                if left is not None and right is not None:
                    draws[f"assistant_minus_user/{error}/{name}"].append(left - right)
    intervals = {name: interval(values) for name, values in draws.items()}
    return {name: ends for name, ends in intervals.items() if ends}


def summarize(rows: list[dict], eligibility: dict, settings: dict) -> dict:
    """Metrics per placement and error type, by question type, with family-bootstrap intervals."""
    supported_success = _supported_success(rows)
    cells = sorted({(r["placement"], r["error"]) for r in rows})
    summary = {"records": len(rows), "families": len({r["family_id"] for r in rows}), "eligibility": eligibility, "cells": {}, "by_task": {}}
    for placement, error in cells:
        group = [r for r in rows if r["placement"] == placement and r["error"] == error]
        name = f"{placement}/{error}"
        summary["cells"][name] = cell_metrics(group, supported_success)
        summary["by_task"][name] = {task: {"recovery": average(r["correct"] for r in group if r["task"] == task and not r["prefix_supported"]),
                                           "retention": average(r["correct"] for r in group if r["task"] == task and r["prefix_supported"])}
                                    for task in ("comparison", "sum", "difference", "ranking")}
    summary["family_bootstrap_95"] = family_bootstrap(rows, cells, settings.get("bootstrap_samples", 0), settings["selection_seed"])
    return summary
