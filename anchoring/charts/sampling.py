"""Sampling of the 500 chart families: values, sibling values, questions and gold answers."""

from __future__ import annotations

import hashlib
import itertools
import random

TASKS = ("comparison", "sum", "difference", "ranking")
CHARTS = ("bar", "line", "pie")
LAYOUTS = {"bar": ("vertical", "horizontal"), "line": ("circle", "diamond"), "pie": (90, 180)}
PALETTE = {
    "red": "#CC3333", "blue": "#3366CC", "green": "#238B45",
    "orange": "#EF8A23", "purple": "#8055B1", "brown": "#8C564B",
}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
# Allowed margin (comparison, ranking) or transfer (sum, difference) per band, in points.
BANDS = {
    "comparison": {"small": (1, 3), "medium": (4, 8), "large": (9, 30)},
    "ranking": {"small": (1, 3), "medium": (4, 8), "large": (9, 30)},
    "sum": {"small": (3, 6), "medium": (7, 12), "large": (13, 20)},
    "difference": {"small": (3, 6), "medium": (7, 12), "large": (13, 20)},
}


def seeded(seed: int, key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big"))


def gold_answer(task: str, values: dict[str, int], params: dict) -> str:
    if task == "ranking":
        ordered = sorted(values, key=lambda label: values[label], reverse=True)
        return ordered[params["rank"] - 1]
    a, b = params["elements"]
    if task == "comparison":
        if values[a] == values[b]:
            raise ValueError("Ambiguous comparison")
        return a if values[a] > values[b] else b
    if task == "sum":
        return str(values[a] + values[b])
    if task == "difference":
        return str(abs(values[a] - values[b]))
    raise ValueError(f"Unknown task: {task}")


def question(task: str, params: dict, variant: int = 0) -> str:
    if task == "ranking":
        return ("Which period has the second-largest share?", "Name the period with the second-highest percentage.")[variant % 2]
    a, b = params["elements"]
    templates = {
        "comparison": (f"Which period has the greater share: {a} or {b}?", f"Between {a} and {b}, which has the larger percentage?"),
        "sum": (f"What is the combined share of {a} and {b}, in percent?", f"Add the percentages for {a} and {b}. What is their total?"),
        "difference": (f"What is the difference between {a} and {b}, in percentage points (larger minus smaller)?", f"How many percentage points separate {a} and {b}? Give the positive difference."),
    }
    return templates[task][variant % 2]


def composition(rng: random.Random, count: int, low: int, high: int) -> list[int]:
    """Sample a bounded, distinct integer composition; reject invalid candidates."""
    remainder = 100 - count * low
    if remainder < 0:
        raise ValueError("The requested minimum shares exceed 100")
    for _ in range(10000):
        cuts = [-1, *sorted(rng.sample(range(remainder + count - 1), count - 1)), remainder + count - 1]
        values = [low + cuts[i + 1] - cuts[i] - 1 for i in range(count)]
        if max(values) <= high and len(set(values)) == count:
            return values
    raise RuntimeError("Cannot sample a valid numerical table")


def margin(task: str, values: list[int], query: tuple[int, int] | None) -> int:
    if task == "ranking":
        a, b, c = sorted(values, reverse=True)[:3]
        return min(a - b, b - c)
    assert query is not None
    return abs(values[query[0]] - values[query[1]])


def answer_index(task: str, values: list[int], query: tuple[int, int] | None):
    if task == "ranking":
        return sorted(range(len(values)), key=values.__getitem__, reverse=True)[1]
    assert query is not None
    a, b = query
    if task == "comparison":
        return a if values[a] > values[b] else b
    if task == "sum":
        return values[a] + values[b]
    return abs(values[a] - values[b])


def make_pair(rng: random.Random, task: str, count: int, band: str, proximity: str, config: dict, seen: set) -> tuple:
    """A value table and its sibling after one transfer; value sets are never reused across families."""
    low, high = config["value_bounds"]
    lower, upper = BANDS[task][band]
    transfer_low, transfer_high = config["transfer_points"]
    pairs = list(itertools.combinations(range(count), 2))
    pairs = [p for p in pairs if (p[1] - p[0] == 1) == (proximity == "adjacent")]
    for _ in range(20000):
        original = composition(rng, count, low, high)
        signature = tuple(sorted(original))
        if signature in seen:
            continue
        query = None if task == "ranking" else rng.choice(pairs)
        before_answer = answer_index(task, original, query)
        if task == "ranking" and not (lower <= margin(task, original, query) <= upper):
            continue
        if task == "comparison":
            a, b = query
            donor, recipient = (a, b) if original[a] > original[b] else (b, a)
            transfers = [(donor, recipient)]
        else:
            transfers = list(itertools.permutations(range(count), 2))
        candidates = []
        for donor, recipient in transfers:
            if task in ("sum", "difference") and sum(i in query for i in (donor, recipient)) != 1:
                continue
            for amount in range(transfer_low, transfer_high + 1):
                if task in ("sum", "difference") and not lower <= amount <= upper:
                    continue
                changed = original.copy()
                changed[donor] -= amount
                changed[recipient] += amount
                if min(changed) < low or max(changed) > high or len(set(changed)) != count:
                    continue
                if tuple(sorted(changed)) in seen:
                    continue
                if answer_index(task, changed, query) == before_answer:
                    continue
                if task in ("comparison", "ranking"):
                    minimum_margin = min(margin(task, original, query), margin(task, changed, query))
                    if not lower <= minimum_margin <= upper:
                        continue
                candidates.append((changed, donor, recipient, amount))
        if candidates:
            changed, donor, recipient, amount = rng.choice(candidates)
            seen.add(signature)
            seen.add(tuple(sorted(changed)))
            return original, changed, query, donor, recipient, amount
    raise RuntimeError(f"No eligible pair for {task}/{count}/{band}")


def slots(config: dict) -> list[dict]:
    """Chart type, question type, layout, number of periods and margin band of every family."""
    result = []
    for chart in CHARTS:
        for task in TASKS:
            rng = seeded(config["seed"], f"slots:{chart}:{task}:full")
            total = config["families"][chart][task]
            strata = list(itertools.product((4, 5, 6), LAYOUTS[chart]))
            rng.shuffle(strata)
            base, extra = divmod(total, len(strata))
            for i, (count, layout) in enumerate(strata):
                n = base + (i < extra)
                bands = ["small", "small", "medium", "medium", "medium", "large", "large"]
                rng.shuffle(bands)
                for j in range(n):
                    result.append({"chart_type": chart, "task": task, "elements": count, "layout": layout, "band": bands[j], "proximity": ("adjacent", "separated")[(i + j) % 2]})
    return result


def make_families(config: dict) -> list[dict]:
    """Two value tables per family that differ by one transfer between two periods, so the gold answer changes.

    The seed strings and family ids are fixed: later random choices are keyed to them.
    """
    seen = set()
    families = []
    for number, slot in enumerate(slots(config), 1):
        rng = seeded(config["seed"], f"case:full:{number}")
        old, new, query, donor, recipient, amount = make_pair(rng, slot["task"], slot["elements"], slot["band"], slot["proximity"], config, seen)
        count = slot["elements"]
        label_kind = ("months", "quarters", "years")[(number - 1) % 3]
        if label_kind == "months":
            start = rng.randrange(13 - count)
            labels = list(MONTHS[start:start + count])
        elif label_kind == "quarters":
            year = rng.randrange(2018, 2025)
            labels = [f"{year + i // 4} Q{i % 4 + 1}" for i in range(count)]
        else:
            start = rng.randrange(2015, 2021)
            labels = [str(start + i) for i in range(count)]
        parameters = {"rank": 2} if slot["task"] == "ranking" else {"elements": [labels[i] for i in query]}
        values = [dict(zip(labels, vector, strict=True)) for vector in (old, new)]
        color_names = list(PALETTE)
        rng.shuffle(color_names)
        colors = {label: color_names[i] for i, label in enumerate(labels)}
        family = {
            "family_id": f"full-case-{number:04d}", "chart_type": slot["chart_type"], "task": slot["task"],
            "parameters": parameters, "labels": labels, "values": values,
            "question": question(slot["task"], parameters, number % 2),
            "references": [gold_answer(slot["task"], value, parameters) for value in values],
            "sampling": {**slot, "label_family": label_kind},
            "color_names": colors,
            "transfer": {"donor": labels[donor], "recipient": labels[recipient], "amount": amount},
        }
        if slot["task"] in ("comparison", "ranking"):
            family["sampling"]["margins"] = [margin(slot["task"], vector, query) for vector in (old, new)]
        families.append(family)
    return families
