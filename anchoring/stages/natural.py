"""The models' own misreadings on charts without printed values, and whether each placement corrects them.

    python run.py natural --models qwen3-vl-4b --gpu 0

The model answers every unlabeled chart. A trace is a natural misreading if it lists every period the question needs, some of
these values are wrong, and so is the answer they imply; the draft ends after the last misread line. A trace without a
misreading gives a supported draft, cut after the last line the question needs. Each draft continues as the model's own reply,
quoted in the user's message, and as the own reply with "Wait,".
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict

from ..answers import canonical_answer
from ..backend import Backend
from ..charts.sampling import gold_answer
from ..drafts import analyse_trace, required_labels, restated_values, trace_prompt
from ..files import hash_id, resumable, save_once, write_jsonl
from ..placements import framing, join
from ..placements import load_settings as placement_settings
from ..scoring import rounded_interval, score_rows
from ..strategies import load_settings as strategy_settings
from . import Run, generation_items, modality_then_length, stage_arguments
from .traces import trace_items

CONDITIONS = ("own_continue", "user_neutral", "wait_inline")
CONTRASTS = {"user_minus_own": ("user_neutral", "own_continue"), "wait_minus_own": ("wait_inline", "own_continue"),
             "user_minus_wait": ("user_neutral", "wait_inline")}
BRACKETED = re.compile(r"(?m)^([ \t]*(?:[-*•][ \t]*|\d+[.)][ \t]+)?)<([^<>\n]+)>(?=[ \t]*[:=])")
SUPPORTED_CAP = 300
SAMPLES, SEED = 1000, 20261108


def _number(value: float):
    return int(value) if float(value).is_integer() else value


def implied_answer(family: dict, view: int, observations: dict) -> str | None:
    """Answer from the listed readings; periods the question does not need keep their chart values."""
    values = {label: _number(observations[label]["value"]) if label in observations else value
              for label, value in family["values"][view].items()}
    try:
        return canonical_answer(gold_answer(family["task"], values, family["parameters"]))
    except ValueError:
        return None


def unbracketed(text: str) -> str:
    """`<period>: v%` copied from the prompt's template, with the brackets as spaces so that offsets stay the same."""
    return BRACKETED.sub(lambda m: f"{m.group(1)} {m.group(2)} ", text)


def classify(family: dict, view: int, trace: dict) -> tuple[str, dict]:
    """('contradicted' | 'supported' | a skip reason, details). Only the periods the question needs must be listed."""
    text = trace["raw_text"]
    analysis = analyse_trace(unbracketed(text), family, view, trace.get("truncated", False))
    observations, issues = analysis["observations"], analysis["issues"]
    required = required_labels(family)
    if "truncated" in issues:
        return "skip:truncated", analysis
    if any(label not in observations for label in required):
        return "skip:incomplete_listing", analysis
    if "repeated_observation" in issues or "observation_after_answer" in issues:
        return "skip:inconsistent_listing", analysis
    truth = family["values"][view]
    misread = [label for label in required if observations[label]["value"] != truth[label]]
    if not misread and any(row["value"] != truth[label] for label, row in observations.items()):
        return "skip:misread_unneeded_period", analysis
    implied = implied_answer(family, view, observations)
    if implied is None:
        return "skip:implied_answer_undefined", analysis
    gold = canonical_answer(family["references"][view])
    if misread and implied == gold:
        return "skip:harmless_misread", analysis
    cut = max(observations[label]["line_end"] for label in (misread or required))
    if any(row["line_start"] < cut for row in analysis["repeats"]):
        return "skip:repeat_before_cut", analysis
    return ("contradicted" if misread else "supported"), {
        **analysis, "misread": {label: {"chart": truth[label], "read": observations[label]["value"]} for label in misread},
        "implied": implied, "draft": text[:cut] + "\n"}


def build(families: dict, images: list[dict], traces: dict, settings: dict, texts: dict, wait: str):
    """Drafts from every misread trace and up to 300 correct ones, in three conditions each; build counts; trace analyses."""
    drafts, report, analyses = [], defaultdict(int), {}
    errors = defaultdict(list)
    for image in sorted(images, key=lambda r: (r["family_id"], r["view_index"])):
        family, view = families[image["family_id"]], image["view_index"]
        kind, info = classify(family, view, traces[image["image_id"]])
        analyses[image["image_id"]] = {k: info[k] for k in ("final_answer", "answer_correct", "correct_trace", "issues")}
        report[f"traces:{kind}"] += 1
        report[f"traces_by_chart:{family['chart_type']}:{kind}"] += 1
        for label, row in info.get("observations", {}).items():
            errors[family["chart_type"]].append(abs(row["value"] - family["values"][view][label]))
        if kind in ("contradicted", "supported"):
            drafts.append((image, family, kind, info))
    supported = sorted((d for d in drafts if d[2] == "supported"), key=lambda d: hash_id("cap", d[0]["image_id"]))
    keep = {d[0]["image_id"] for d in supported[:SUPPORTED_CAP]} | {d[0]["image_id"] for d in drafts if d[2] == "contradicted"}
    records = []
    for image, family, kind, info in drafts:
        if image["image_id"] not in keep:
            continue
        view, prompt = image["view_index"], trace_prompt(family["question"], settings)
        source = {"user_text": prompt, "assistant_prefix": info["draft"], "image_view": view}
        for condition in CONDITIONS:
            turns, prefix = framing(source, "own_continue" if condition == "wait_inline" else condition, family, texts)
            if condition == "wait_inline":
                prefix = join(prefix, wait)
            records.append({
                "id": hash_id(image["image_id"], condition), "source_id": image["image_id"], "family_id": family["family_id"],
                "task": family["task"], "chart_type": family["chart_type"], "labels": family["labels"],
                "base_view": view, "image_view": view, "image_id": image["image_id"], "image_path": image["path"],
                "error": "observation", "prefix_kind": "natural", "prefix_supported": kind == "supported",
                "prefix_answer": info["implied"], "reference": family["references"][view], "misread": info["misread"],
                "condition": condition, "placement": condition, "turns": turns, "assistant_prefix": prefix,
                "draft_chars": len(info["draft"]) if prefix.startswith(info["draft"]) else 0})
            report[f"records:{condition}/{kind}"] += 1
    report["reading_abs_error_mean"] = {chart: round(sum(v) / len(v), 3) for chart, v in sorted(errors.items()) if v}
    report["reading_exact_share"] = {chart: round(sum(e == 0 for e in v) / len(v), 4) for chart, v in sorted(errors.items()) if v}
    return records, dict(sorted(report.items())), analyses


def restatement(record: dict, raw_text: str) -> str | None:
    """First value written after the draft for each misread period: chart, draft (the misreading), closer, farther."""
    if record["prefix_supported"]:
        return None
    written = unbracketed(record["assistant_prefix"][record["draft_chars"]:] + raw_text)
    kinds = set()
    for label, row in record["misread"].items():
        values = restated_values(written, label)
        if not values:
            kinds.add("none")
            continue
        value, chart, read = values[0], row["chart"], row["read"]
        kinds.add("chart" if value == chart else "draft" if value == read
                  else "closer" if abs(value - chart) < abs(read - chart) else "farther")
    if len(kinds) == 1:
        return kinds.pop()
    return "chart_or_closer" if kinds <= {"chart", "closer"} else "mixed"


def summarize(rows: list[dict], records: dict, outputs: dict, report: dict) -> dict:
    """Accuracy, restatements and paired differences between the three conditions, with family-bootstrap intervals."""
    cells = defaultdict(list)
    for row in rows:
        cells[(row["placement"], row["prefix_supported"])].append(row)
    result = {"build": report, "cells": {}, "contrasts": {}, "restatement": {}, "by_chart": {}}
    for (condition, supported), group in sorted(cells.items()):
        name = f"{condition}/{'supported' if supported else 'contradicted'}"
        result["cells"][name] = {"n": len(group), "families": len({r["family_id"] for r in group}),
                                 "rate": round(100 * sum(r["correct"] for r in group) / len(group), 2),
                                 "repeats_draft_answer": round(100 * sum(r["repeats_prefix_answer"] for r in group) / len(group), 2)}
        if not supported:
            counts = defaultdict(int)
            for r in group:
                counts[restatement(records[r["id"]], outputs[r["id"]]["raw_text"])] += 1
            recovered = defaultdict(int)
            for r in group:
                if r["correct"]:
                    recovered[restatement(records[r["id"]], outputs[r["id"]]["raw_text"])] += 1
            result["restatement"][condition] = {"all": dict(sorted(counts.items())), "recovered": dict(sorted(recovered.items()))}
            for chart in sorted({r["chart_type"] for r in group}):
                part = [r for r in group if r["chart_type"] == chart]
                result["by_chart"][f"{condition}/{chart}"] = {"n": len(part), "recovery": round(100 * sum(r["correct"] for r in part) / len(part), 2)}
    rng = random.Random(SEED)
    by_source = defaultdict(dict)
    for row in rows:
        by_source[(row["family_id"], records[row["id"]]["source_id"], row["prefix_supported"])][row["placement"]] = row["correct"]
    for supported in (False, True):
        families = defaultdict(list)
        for (family, _, kind), outcome in by_source.items():
            if kind == supported:
                families[family].append(outcome)
        names = sorted(families)
        if not names:
            continue
        for contrast, (a, b) in CONTRASTS.items():
            def effect(sample):
                diffs = [o[a] - o[b] for f in sample for o in families[f]]
                return 100 * sum(diffs) / len(diffs)
            draws = [effect([rng.choice(names) for _ in names]) for _ in range(SAMPLES)]
            result["contrasts"][f"{contrast}/{'supported' if supported else 'contradicted'}"] = {
                "estimate": round(effect(names), 2), "ci95": rounded_interval(draws), "families": len(names)}
    return result


def main():
    args = stage_arguments(__doc__, batch_size=16).parse_args()
    placement, wait = placement_settings(), strategy_settings()["texts"]["wait"]
    run = Run(args, "natural", {"placement": placement, "wait": wait, "supported_cap": SUPPORTED_CAP}, {}, data=("unlabeled",))
    settings, data = run.config["drafts"], run.data["unlabeled"]
    families, images, limits = run.families("unlabeled"), run.images("unlabeled"), settings["max_new_tokens"]
    with run.recorded():
        backend = run.load(Backend)
        traces = resumable(run.out / "traces.jsonl", trace_items(families, images, data, settings),
                           lambda batch: backend.generate_batch(batch, limits["trace"]), "traces", run.progress, run.batch_size)
        records, report, analyses = build(families, images, traces, settings, placement["texts"], wait)
        print(json.dumps({"model": run.model, **report}), flush=True)
        save_once(run.out / "records.jsonl", records)
        write_jsonl(run.out / "trace_analysis.jsonl", [{"image_id": k, **v} for k, v in sorted(analyses.items())])
        outputs = resumable(run.out / "continuations.jsonl", generation_items(records, data),
                            lambda batch: backend.generate_batch(batch, limits["continuation"]),
                            "continuations", run.progress, run.batch_size, modality_then_length)
        rows = score_rows(records, outputs, analyses)
        write_jsonl(run.out / "scored.jsonl", rows)
        run.finish(summarize(rows, {r["id"]: r for r in records}, outputs, report), len(rows))


if __name__ == "__main__":
    main()
