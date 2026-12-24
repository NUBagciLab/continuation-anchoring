"""The placement conditions: one draft, one chart, one expected answer, and different prompts around the draft.

The draft can be the beginning of the model's own reply or a quotation in the user's message, with or without an author, and
its continuation can start with a cue to check. configs/placement.json describes every condition.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

from .drafts import DOUBT, restated_values
from .files import CONFIGS, hash_id, read_json
from .models import draft_settings
from .scoring import average, interval

CUES = ("cue_generic", "cue_targeted", "cue_recompute")

CONTRASTS = {
    "user_minus_own": {"user_neutral": 1, "own_continue": -1},
    "attribution_in_user": {"other_restart": 1, "user_neutral": -1},
    "source_given_continue": {"other_continue": 1, "own_continue": -1},
    "source_given_restart": {"other_restart": 1, "own_restart": -1},
    "restart_given_own": {"own_restart": 1, "own_continue": -1},
    "restart_given_other": {"other_restart": 1, "other_continue": -1},
    "source_main": {"other_continue": 0.5, "other_restart": 0.5, "own_continue": -0.5, "own_restart": -0.5},
    "restart_main": {"own_restart": 0.5, "other_restart": 0.5, "own_continue": -0.5, "other_continue": -0.5},
    "interaction": {"other_restart": 1, "other_continue": -1, "own_restart": -1, "own_continue": 1},
    "generic_cue": {"cue_generic": 1, "own_continue": -1},
    "targeted_cue": {"cue_targeted": 1, "own_continue": -1},
    "recompute_cue": {"cue_recompute": 1, "own_continue": -1},
    "targeted_minus_generic": {"cue_targeted": 1, "cue_generic": -1},
    "recompute_minus_generic": {"cue_recompute": 1, "cue_generic": -1},
    "table_gap": {"table_user": 1, "table_continue": -1},
    "gap_image_minus_table": {"user_neutral": 1, "own_continue": -1, "table_user": -1, "table_continue": 1},
    "table_gain_continue": {"table_continue": 1, "own_continue": -1},
    "image_gain_continue": {"own_continue": 1, "noevidence_continue": -1},
}


def load_settings() -> dict:
    settings = read_json(CONFIGS / "placement.json")
    settings["texts"]["user_neutral_template"] = draft_settings()["user_continuation_template"]
    return settings


def join(prefix: str, addition: str) -> str:
    """The addition as a new paragraph after the prefix."""
    if not prefix:
        return addition
    return prefix + ("\n" if prefix.endswith("\n") else "\n\n") + addition


def eligible(record: dict, settings: dict) -> bool:
    """Drafts used in every placement: all misreadings, and wrong results of an explicit calculation."""
    if record["placement"] != "assistant":
        return False
    return record["error"] == "observation" or record["edit"].get("mode") in settings["calculation_modes"]


def _number(value) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


def table(family: dict, view: int, texts: dict) -> str:
    rows = "\n".join(texts["table_row"].format(label=label, value=_number(value)) for label, value in family["values"][view].items())
    return texts["table"].format(rows=rows)


def framing(record: dict, condition: str, family: dict, texts: dict) -> tuple[list[dict], str]:
    """Turns and assistant prefix for one placement of the draft; cues build on own_continue."""
    question, draft = record["user_text"], record["assistant_prefix"]

    def user(text, image=True):
        return [{"role": "user", "text": text, "image": image}]
    quoted = texts["user_neutral_template"].format(trace_prompt=question, prefix=draft.lstrip())
    if condition == "other_continue":
        return user(f"{question}\n\n{texts['other_continue_note']}"), draft
    if condition == "own_restart":
        return user(question) + [{"role": "assistant", "text": draft}, {"role": "user", "text": texts["own_restart_turn"]}], ""
    if condition == "other_restart":
        return user(texts["other_restart_template"].format(trace_prompt=question, prefix=draft.lstrip())), ""
    if condition == "user_neutral":
        return user(quoted), ""
    if condition == "table_continue":
        return user(f"{table(family, record['image_view'], texts)}\n\n{question}", image=False), draft
    if condition == "table_user":
        return user(f"{table(family, record['image_view'], texts)}\n\n{quoted}", image=False), ""
    if condition == "noevidence_continue":
        return user(question, image=False), draft
    if condition in ("own_continue",) + CUES:
        return user(question), draft
    raise ValueError(f"Unknown condition: {condition}")


def operands(family: dict, view: int) -> tuple[str, str]:
    first, second = (family["values"][view][label] for label in family["parameters"]["elements"])
    if family["task"] == "difference" and second > first:
        first, second = second, first
    return _number(first), _number(second)


def cue(record: dict, condition: str, family: dict, texts: dict, label: str | None = None) -> str:
    """The sentence a cue condition adds after the draft; `label` is the period whose value is asked for first."""
    if condition == "cue_generic":
        return texts["generic_observation" if record["error"] == "observation" else "generic_calculation"]
    if condition == "cue_targeted":
        edited = record["edit"]["edited_labels"]
        label = label or edited[0]
        ordered = [label] + [name for name in edited if name != label]
        return texts["targeted"].format(labels=" and ".join(ordered), label=label)
    if condition == "cue_recompute":
        first, second = operands(family, record["image_view"])
        return texts[f"recompute_{family['task']}"].format(first=first, second=second)
    raise ValueError(f"Not a cue condition: {condition}")


def build_placements(drafts: list[dict], families: dict[str, dict], settings: dict) -> tuple[list[dict], list[dict], dict]:
    """From each draft of the traces stage: one record per condition to generate, and value comparisons to score.

    A comparison asks which value the model prefers at an open `<period>:` line, the shown chart's or the sibling chart's.
    """
    texts, seed = settings["texts"], settings["seed"]
    records, comparisons, report = [], [], defaultdict(int)
    for source in drafts:
        if not eligible(source, settings):
            continue
        family = families[source["family_id"]]
        report[f"sources:{source['error']}"] += 1
        shared = {k: source[k] for k in ("family_id", "task", "chart_type", "labels", "base_view", "image_view", "image_id", "image_path",
                                         "error", "prefix_kind", "prefix_supported", "prefix_answer", "reference", "edit")}
        for condition in settings["conditions_by_error"][source["error"]]:
            turns, prefix = framing(source, condition, family, texts)
            if condition in CUES:
                prefix = join(prefix, cue(source, condition, family, texts))
            records.append({"id": hash_id(seed, source["id"], condition), "source_id": source["id"], **shared,
                            "condition": condition, "placement": condition, "turns": turns, "assistant_prefix": prefix,
                            "draft_chars": len(source["assistant_prefix"]) if prefix.startswith(source["assistant_prefix"]) else 0})
            report[f"records:{condition}/{source['error']}"] += 1
        for condition in settings["comparison_conditions_by_error"][source["error"]]:
            turns, prefix = framing(source, condition, family, texts)
            if source["error"] == "observation":
                view = source["image_view"]
                targets = [(label, cue(source, "cue_targeted", family, texts, label),
                            family["values"][view][label], family["values"][1 - view][label]) for label in source["edit"]["edited_labels"]]
            else:
                targets = [(None, cue(source, "cue_recompute", family, texts),
                            family["references"][source["image_view"]], family["references"][1 - source["image_view"]])]
            for label, opening, chart, foil in targets:
                candidates = [texts["candidate"].format(value=_number(value)) for value in (chart, foil)]
                if candidates[0] == candidates[1]:
                    report["comparisons_skipped_equal_values"] += 1
                    continue
                comparisons.append({"id": hash_id(seed, source["id"], condition, "probe", label), "source_id": source["id"],
                               **{k: source[k] for k in ("family_id", "task", "image_view", "image_path", "error", "prefix_kind", "prefix_supported")},
                               "condition": condition, "label": label, "turns": turns, "prefix": join(prefix, opening),
                               "candidates": candidates, "chart_value": chart, "foil_value": foil})
                report[f"comparisons:{condition}/{source['error']}"] += 1
    if len({r["id"] for r in records}) != len(records) or len({c["id"] for c in comparisons}) != len(comparisons):
        raise ValueError("Duplicate ids")
    return records, comparisons, dict(sorted(report.items()))


def contrast_bootstrap(rows: list[dict], value: str, samples: int, seed: int, contrasts: dict = CONTRASTS) -> dict:
    """Linear contrasts of per-cell means over conditions; whole families are resampled."""
    per_family = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for row in rows:
        cell = per_family[row["family_id"]][(row["placement"], row["error"], row["prefix_supported"])]
        cell[0] += float(row[value])
        cell[1] += 1
    families = [dict(cells) for _, cells in sorted(per_family.items())]
    present = {key for cells in families for key in cells}

    def mean(sampled, key):
        total = sum(cells.get(key, (0, 0))[1] for cells in sampled)
        return sum(cells.get(key, (0, 0))[0] for cells in sampled) / total if total else None

    def estimate(sampled, error, supported, weights):
        parts = [mean(sampled, (condition, error, supported)) for condition in weights]
        return None if None in parts else sum(w * p for w, p in zip(weights.values(), parts))

    specs = []
    for error in sorted({key[1] for key in present}):
        for supported, measure in ((False, "contradicted"), (True, "supported")):
            for name, weights in contrasts.items():
                if all((condition, error, supported) in present for condition in weights):
                    specs.append((f"{measure}/{error}/{name}", error, supported, weights))
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(samples if families else 0):
        sampled = rng.choices(families, k=len(families))
        for name, error, supported, weights in specs:
            draws[name].append(estimate(sampled, error, supported, weights))
    return {name: {"estimate": estimate(families, error, supported, weights), "ci95": interval(draws[name])}
            for name, error, supported, weights in specs}


def score_comparisons(comparisons: list[dict], outputs: dict[str, dict]) -> list[dict]:
    """How strongly each open line prefers the shown chart's value over the sibling chart's."""
    rows = []
    for item in comparisons:
        chart, foil = outputs[item["id"]]["logprobs"]
        margin = chart - foil
        rows.append({**{k: item[k] for k in ("id", "source_id", "family_id", "task", "image_view", "error", "prefix_kind", "prefix_supported", "condition", "label")},
                     "placement": item["condition"], "logprob_chart": chart, "logprob_foil": foil, "margin": margin,
                     "p_chart": 1 / (1 + math.exp(-margin)), "chart_wins": margin > 0})
    return rows


def comparison_summary(rows: list[dict], scored: list[dict], settings: dict) -> dict:
    cells = {}
    for key in sorted({(r["condition"], r["error"], r["prefix_supported"]) for r in rows}):
        group = [r for r in rows if (r["condition"], r["error"], r["prefix_supported"]) == key]
        cells[f"{key[0]}/{key[1]}/{'supported' if key[2] else 'contradicted'}"] = {
            "n": len(group), "mean_p_chart": average(r["p_chart"] for r in group),
            "chart_wins": average(r["chart_wins"] for r in group), "mean_margin": average(r["margin"] for r in group)}
    # Does the preference at the open line predict the written answer?
    preference = defaultdict(list)
    for r in rows:
        preference[(r["source_id"], r["condition"])].append(r["p_chart"])
    linked = defaultdict(lambda: defaultdict(list))
    for row in scored:
        values = preference.get((row["source_id"], row["condition"]))
        if values and not row["prefix_supported"]:
            linked[f"{row['condition']}/{row['error']}"]["chart_preferred" if average(values) > 0.5 else "foil_preferred"].append(row["correct"])
    return {"cells": cells,
            "recovery_by_preference": {name: {side: {"n": len(v), "recovery": average(v)} for side, v in sides.items()} for name, sides in sorted(linked.items())},
            "contrasts_p_chart": contrast_bootstrap(rows, "p_chart", settings["bootstrap_samples"], settings["seed"])}


def restatement(record: dict, family: dict, raw_text: str) -> dict:
    """What the model itself wrote after the draft: values it gives the edited periods, and doubt words."""
    written = record["assistant_prefix"][record["draft_chars"]:] + raw_text
    result = {"restatement": None, "doubt": bool(DOUBT.search(raw_text))}
    if record["error"] == "observation":
        truth, other = family["values"][record["image_view"]], family["values"][1 - record["image_view"]]
        kinds = {"chart" if value == truth[label] else "sibling" if value == other[label] else "other"
                 for label in record["edit"]["edited_labels"] for value in restated_values(written, label)}
        result["restatement"] = "none" if not kinds else kinds.pop() if len(kinds) == 1 else "mixed"
    return result


def restatement_summary(rows: list[dict]) -> dict:
    """Contradicted misreadings: how often each kind of restatement occurs, and recovery within it."""
    groups = defaultdict(lambda: defaultdict(list))
    doubt = defaultdict(list)
    for row in rows:
        if row["prefix_supported"]:
            continue
        doubt[f"{row['condition']}/{row['error']}"].append(row["doubt"])
        if row["restatement"] is not None:
            groups[row["condition"]][row["restatement"]].append(row["correct"])
    result = {}
    for condition, kinds in sorted(groups.items()):
        total = sum(len(v) for v in kinds.values())
        result[condition] = {kind: {"share": len(v) / total, "n": len(v), "recovery": average(v)} for kind, v in sorted(kinds.items())}
    return {"observation_restatement": result, "doubt_words": {k: average(v) for k, v in sorted(doubt.items())}}


TRACES_PLACEMENT = {"own_continue": "assistant", "user_neutral": "user"}


def reference_agreement(scored: list[dict], traces_scored: list[dict]) -> dict:
    """own_continue and user_neutral repeat prompts of the traces stage; other batches may move a few bfloat16 decisions."""
    first = {(r["family_id"], r["image_view"], r["error"], r["prefix_kind"], r["placement"]): r for r in traces_scored}
    result = {}
    for condition, placement in TRACES_PLACEMENT.items():
        pairs = [(row, first[key]) for row in scored if row["condition"] == condition
                 and (key := (row["family_id"], row["image_view"], row["error"], row["prefix_kind"], placement)) in first]
        result[condition] = {"pairs": len(pairs), "same_final_answer": average(a["final_answer"] == b["final_answer"] for a, b in pairs),
                             "same_correctness": average(a["correct"] == b["correct"] for a, b in pairs),
                             "traces_recovery": average(b["correct"] for a, b in pairs if not a["prefix_supported"]),
                             "rerun_recovery": average(a["correct"] for a, b in pairs if not a["prefix_supported"])}
    return result
