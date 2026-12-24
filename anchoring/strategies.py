"""Ways to spend more tokens on a contradicted draft: sampling, cues to think or wait, and reflection after answering.

Every record extends an own_continue draft of the placement stage, so the draft, chart and expected answer are the same.
The strategies are compared with one grounding sentence (cue_generic) and with restarting, on the same families.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import comb

from .answers import canonical_answer, strict_answer
from .files import CONFIGS, hash_id, hash_order, read_json
from .placements import contrast_bootstrap, join
from .scoring import average, extract_answer

GREEDY = ("wait_inline", "think_inline", "reflect_wait", "reflect_check")
REFLECT = ("reflect_wait", "reflect_check")
SAMPLED = "sample_continue"

CONTRASTS = {
    "majority_minus_greedy": {"sample_majority": 1, "own_continue": -1},
    "pass_at_k_minus_greedy": {"sample_pass_at_k": 1, "own_continue": -1},
    "check_minus_pass_at_k": {"cue_generic": 1, "sample_pass_at_k": -1},
    "check_minus_majority": {"cue_generic": 1, "sample_majority": -1},
    "restart_minus_pass_at_k": {"own_restart": 1, "sample_pass_at_k": -1},
    "wait_minus_greedy": {"wait_inline": 1, "own_continue": -1},
    "check_minus_wait": {"cue_generic": 1, "wait_inline": -1},
    "check_minus_think": {"cue_generic": 1, "think_inline": -1},
    "reflect_check_minus_reflect_wait": {"reflect_check": 1, "reflect_wait": -1},
    "inline_check_minus_reflect_check": {"cue_generic": 1, "reflect_check": -1},
}


def load_settings() -> dict:
    return read_json(CONFIGS / "strategies.json")


def family_subset(family_ids: set[str], count: int | None, seed: int) -> list[str]:
    """The first `count` families (None: all) in a hash order that is the same for every model."""
    return hash_order(family_ids, seed)[:count]


def build_strategies(placements: list[dict], outputs: dict[str, dict], placement_texts: dict, settings: dict,
                     families: int | None = None) -> tuple[list[dict], list[dict], dict]:
    """Greedy and sampled records from the own_continue drafts; the reflect conditions extend the saved first reply."""
    seed, texts, k = settings["seed"], settings["texts"], settings["sampling"]["k"]
    sources = [r for r in placements if r["condition"] == "own_continue"]
    chosen = set(family_subset({r["family_id"] for r in sources}, families, seed))
    greedy, sampled, report = [], [], Counter()
    for source in sources:
        if source["family_id"] not in chosen:
            continue
        report[f"sources:{source['error']}"] += 1
        base = {key: value for key, value in source.items() if key not in ("id", "condition", "placement", "assistant_prefix")}
        draft = source["assistant_prefix"]
        check = placement_texts["generic_observation" if source["error"] == "observation" else "generic_calculation"]
        first = outputs[source["id"]]
        for condition in GREEDY:
            if condition in REFLECT and first.get("truncated"):
                report[f"skipped_truncated_first_pass:{condition}"] += 1
                continue
            if condition == "wait_inline":
                prefix = join(draft, texts["wait"])
            elif condition == "think_inline":
                prefix = join(draft, texts["think"])
            else:
                prefix = join((draft + first["raw_text"]).rstrip(), texts["wait"] if condition == "reflect_wait" else check)
            greedy.append({**base, "id": hash_id(seed, source["id"], condition), "placement_id": source["id"], "condition": condition,
                           "placement": condition, "assistant_prefix": prefix,
                           "first_pass_tokens": first.get("new_tokens") if condition in REFLECT else 0})
            report[f"records:{condition}/{source['error']}"] += 1
        if not source["prefix_supported"]:
            for index in range(k):
                sampled.append({**base, "id": hash_id(seed, source["id"], SAMPLED, index), "placement_id": source["id"], "condition": SAMPLED,
                                "placement": SAMPLED, "sample_index": index, "assistant_prefix": draft, "first_pass_tokens": 0})
            report[f"records:{SAMPLED}/{source['error']}"] += k
    report["families"] = len(chosen)
    if len({r["id"] for r in greedy + sampled}) != len(greedy) + len(sampled):
        raise ValueError("Duplicate ids")
    return greedy, sampled, dict(sorted(report.items()))


def reflection_view(record: dict, output: dict) -> tuple[dict, dict, bool]:
    """The record and output to score, and whether the reflection states an answer of its own.

    A reflection without one leaves the first-pass answer standing. Scoring the whole reply instead would
    read the first pass's 'Answer:' line with the cue after it, which the extractor rejects as unresolved.
    """
    first_pass, separator, cue = record["assistant_prefix"].rpartition("\n\n")
    if not separator:
        raise ValueError(f"Reflect prefix without a cue: {record['id']}")
    reflection = cue + output["raw_text"]
    answered = (strict_answer(reflection) is not None
                or extract_answer(reflection, record["task"], record["labels"])["mode"] != "unresolved")
    if answered:
        return record, output, True
    return {**record, "assistant_prefix": first_pass}, {**output, "raw_text": ""}, False


def pass_at(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al., 2021)."""
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def majority(answers: list, reference) -> float:
    """Expected correctness of a plurality vote over resolved answers, ties broken uniformly."""
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return 0.0
    top = max(counts.values())
    winners = [a for a, n in counts.items() if n == top]
    return float(reference in winners) / len(winners)


def sample_summary(rows: list[dict], k: int) -> tuple[list[dict], dict]:
    """Per-draft aggregates of the k samples, as rows in the shape contrast_bootstrap reads, plus exploration measures."""
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["placement_id"]].append(row)
    aggregates, measures = [], defaultdict(lambda: defaultdict(list))
    for group in by_source.values():
        if len(group) != k:
            raise ValueError(f"Expected {k} samples per draft, found {len(group)}")
        first, n, c = group[0], len(group), sum(r["correct"] for r in group)
        reference = canonical_answer(first["reference"])
        values = {f"sample_pass_at_{size}": pass_at(n, c, size) for size in (1, 2, 4, k)}
        values.update(sample_pass_at_k=values[f"sample_pass_at_{k}"], sample_majority=majority([r["final_answer"] for r in group], reference))
        for name, value in values.items():
            aggregates.append({**{key: first[key] for key in ("family_id", "task", "error", "prefix_supported")},
                               "placement_id": first["placement_id"], "placement": name, "condition": name, "correct": value})
        cell = measures[first["error"]]
        answers = [r["final_answer"] for r in group]
        cell["distinct_answers"].append(len(set(answers)))
        cell["all_samples_agree"].append(len(set(answers)) == 1)
        cell["share_repeating_draft_answer"].append(average(r["repeats_prefix_answer"] for r in group))
        cell["any_sample_correct"].append(c > 0)
        cell["sample_tokens"].append(sum(r["new_tokens"] or 0 for r in group))
        for kind in ("chart", "sibling", "none", "other", "mixed"):
            if first["error"] == "observation":
                cell[f"restatement_{kind}"].append(average(r["restatement"] == kind for r in group))
    exploration = {error: {name: average(values) for name, values in sorted(cell.items())} for error, cell in sorted(measures.items())}
    return aggregates, exploration


def token_costs(rows: list[dict]) -> dict:
    """Mean generated tokens per draft for each strategy; reflection pays for its first pass too."""
    cost = defaultdict(list)
    per_draft = defaultdict(int)
    for row in rows:
        spent = (row.get("new_tokens") or 0) + (row.get("first_pass_tokens") or 0)
        if row["condition"] == SAMPLED:
            per_draft[(row["placement_id"], row["error"])] += spent
        else:
            cost[f"{row['condition']}/{row['error']}/{'supported' if row['prefix_supported'] else 'contradicted'}"].append(spent)
    for (_, error), spent in per_draft.items():
        cost[f"{SAMPLED}/{error}/contradicted"].append(spent)
    return {name: {"n": len(values), "mean_generated_tokens": average(values)} for name, values in sorted(cost.items())}


def cells(rows: list[dict]) -> dict:
    """Share of correct answers per condition, error type and support."""
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['condition']}/{row['error']}/{'supported' if row['prefix_supported'] else 'contradicted'}"].append(row["correct"])
    return {name: {"n": len(values), "correct": average(values)} for name, values in sorted(groups.items())}


def analyse(greedy_rows: list[dict], sample_rows: list[dict], placement_rows: list[dict], settings: dict) -> dict:
    """Strategy table, contrasts with family-bootstrap intervals, exploration measures and token costs."""
    aggregates, exploration = sample_summary(sample_rows, settings["sampling"]["k"])
    strategies = greedy_rows + placement_rows + aggregates
    levels = {f"level:{name}": {name: 1} for name in sorted({r["placement"] for r in strategies})}
    samples, seed = settings["bootstrap_samples"], settings["seed"]
    answered = defaultdict(list)
    for row in greedy_rows:
        if row["condition"] in REFLECT:
            answered[f"{row['condition']}/{row['error']}/{'supported' if row['prefix_supported'] else 'contradicted'}"].append(row["reflection_answered"])
    return {"cells": cells(strategies),
            "contrasts": contrast_bootstrap(strategies, "correct", samples, seed, {**levels, **CONTRASTS}),
            "exploration": exploration,
            "reflection_answered": {name: average(values) for name, values in sorted(answered.items())},
            "token_costs": token_costs(greedy_rows + sample_rows + placement_rows)}
