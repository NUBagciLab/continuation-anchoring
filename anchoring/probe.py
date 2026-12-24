"""The linear probe: does the hidden state tell that the draft contradicts the chart?

Every family gives four items per condition, each draft text once with the chart it was read from and once with the sibling
chart. Neither the text nor the chart alone predicts the label; only their agreement does.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from .classifiers import auroc, condition_layer, direction, family_draws, family_folds, weighted_auroc
from .drafts import observation_lines
from .files import CONFIGS, hash_id, hash_rank, read_json
from .placements import join
from .scoring import interval

LABELS = ("contradicted", "draft_view", "image_view", "random")
PREFIX_MATCHED = ("cue_generic", "cue_targeted", "wait_inline", "think_inline")


def load_settings() -> dict:
    return read_json(CONFIGS / "probe.json")


def value_chars(draft: str, labels: list[str], expected: dict) -> list[int]:
    """Offset of the last digit of each edited period's first listed value; the value must be the one the draft carries."""
    found = observation_lines(draft, labels)
    offsets = []
    for label in labels:
        if not found[label]:
            raise ValueError(f"Edited period {label!r} is not listed in the draft")
        row = found[label][0]
        if row["value"] != float(expected[label]):
            raise ValueError(f"Draft lists {label}={row['value']}, expected {expected[label]}")
        offsets.append(row["value_end"] - 1)
    return offsets


def build_items(records: list[dict], families: dict[str, dict], phrases: dict, settings: dict,
                scored: dict[str, dict] | None = None, strategy_scored: dict[tuple, dict] | None = None) -> tuple[list[dict], dict]:
    """One item per misreading prompt in the chosen conditions; phrase conditions extend the own_continue draft.

    `phrases` gives the text of each phrase condition (`wait` for wait_inline). The two scored tables give the written outcome.
    """
    seed = settings["seed"]
    wanted = set(settings["conditions"])
    misreadings = [r for r in records if r["error"] == "observation"]
    drafts = {r["source_id"]: r["assistant_prefix"] for r in misreadings if r["condition"] == "own_continue"}
    report = Counter()
    items = []

    def item(record, key, condition, turns, prefix, outcome):
        family = families[record["family_id"]]
        draft_view = record["base_view"] if record["prefix_kind"] == "original" else 1 - record["base_view"]
        contradicted = draft_view != record["image_view"]
        if contradicted == record["prefix_supported"]:
            raise ValueError(f"Supported flag disagrees with the draft and image views: {record['id']}")
        draft = drafts[record["source_id"]]
        labels = record["edit"]["edited_labels"]
        return {"key": key, "condition": condition, "source_id": record["source_id"], "placement_id": record["id"],
                "family_id": record["family_id"], "task": record["task"], "image_path": record["image_path"],
                "image_view": record["image_view"], "base_view": record["base_view"], "prefix_kind": record["prefix_kind"],
                "draft_view": draft_view, "contradicted": contradicted, "edited_labels": labels,
                "turns": turns, "prefix": prefix, "draft": draft,
                "value_chars": value_chars(draft, labels, family["values"][draft_view]),
                "correct": None if outcome is None else bool(outcome["correct"])}

    for record in misreadings:
        if record["source_id"] not in drafts:
            raise ValueError(f"No own_continue draft for source {record['source_id']}")
        if record["condition"] in wanted:
            outcome = scored.get(record["id"]) if scored is not None else None
            items.append(item(record, record["id"], record["condition"], record["turns"], record["assistant_prefix"], outcome))
            report[f"items:{record['condition']}"] += 1
            report[f"outcomes:{record['condition']}"] += outcome is not None
        if record["condition"] == "own_continue":
            for condition in settings["phrase_conditions"]:
                text = phrases[condition.removesuffix("_inline")]
                outcome = strategy_scored.get((record["id"], condition)) if strategy_scored is not None else None
                items.append(item(record, hash_id(seed, record["id"], condition), condition, record["turns"],
                                  join(record["assistant_prefix"], text), outcome))
                report[f"items:{condition}"] += 1
                report[f"outcomes:{condition}"] += outcome is not None
    items = balanced(items, report)
    add_random_labels(items, seed)
    if len({i["key"] for i in items}) != len(items):
        raise ValueError("Duplicate item keys")
    return items, dict(sorted(report.items()))


def balanced(items: list[dict], report: Counter) -> list[dict]:
    """Keep families whose four items cover every draft-by-image pairing; anything else would let one side predict the label."""
    groups = defaultdict(list)
    for entry in items:
        groups[(entry["condition"], entry["family_id"])].append(entry)
    kept = []
    for (condition, _), group in sorted(groups.items()):
        pairs = sorted((e["draft_view"], e["image_view"]) for e in group)
        if pairs != [(0, 0), (0, 1), (1, 0), (1, 1)]:
            report[f"dropped_unbalanced_family:{condition}"] += 1
            continue
        drafts = {e["draft_view"]: e["draft"] for e in group}
        if any(e["draft"] != drafts[e["draft_view"]] for e in group):
            raise ValueError("One draft view carries two different texts")
        kept += group
    return kept


def add_random_labels(items: list[dict], seed: int) -> None:
    """The chance control: two of each family's four items, picked by hash."""
    groups = defaultdict(list)
    for entry in items:
        groups[(entry["condition"], entry["family_id"])].append(entry)
    for group in groups.values():
        for rank, entry in enumerate(sorted(group, key=lambda e: hash_rank(seed, e["key"]))):
            entry["random"] = rank < 2


def run_analysis(torch, items: list[dict], load_layer, n_layers: int, settings: dict, device) -> tuple[dict, list[dict], dict]:
    """Per position, layer and condition: out-of-fold AUROC for every label, transfer between conditions, link to outcomes."""
    grid, n_folds, samples, seed = settings["ridge_grid"], settings["folds"], settings["bootstrap_samples"], settings["seed"]
    conditions = [c for c in settings["conditions"] + settings["phrase_conditions"] if any(i["condition"] == c for i in items)]
    fold_map = family_folds((i["family_id"] for i in items), n_folds, seed)
    rows = {c: [n for n, i in enumerate(items) if i["condition"] == c] for c in conditions}
    folds = torch.tensor([fold_map[i["family_id"]] for i in items], device=device)
    Y = torch.tensor([[float(i[label]) for label in LABELS] for i in items], dtype=torch.float64, device=device)
    family_ids = {fid: n for n, fid in enumerate(sorted({i["family_id"] for i in items}))}
    family_index = torch.tensor([family_ids[i["family_id"]] for i in items], device=device)
    draws = {c: family_draws(torch, family_index[rows[c]], len(family_ids), samples, seed) for c in conditions}
    positions = list(settings["positions"])
    curves = {p: {label: {c: {"auroc": [], "ci95": [], "ridge_choice": []} for c in conditions} for label in LABELS} for p in positions}
    transfer = {p: {source: {target: [] for target in conditions} for source in conditions} for p in positions}
    oof_main = {p: torch.zeros(len(items), n_layers, dtype=torch.float64) for p in positions}
    directions = {}
    prefix_check = {p: {} for p in positions}
    own = {i["source_id"]: n for n, i in enumerate(items) if i["condition"] == "own_continue"}
    for p in positions:
        for layer in range(n_layers):
            X = torch.from_numpy(load_layer(p, layer)).to(device=device, dtype=torch.float64)
            if not torch.isfinite(X).all():
                raise ValueError(f"Non-finite hidden states at {p} layer {layer}")
            fitted = {}
            for c in conditions:
                index = torch.tensor(rows[c], device=device)
                result = condition_layer(torch, X[index], Y[index], folds[index], grid, n_folds)
                fitted[c] = (index, result)
                oof_main[p][index.cpu(), layer] = result["oof"][:, 0].cpu()
                for column, label in enumerate(LABELS):
                    scores, truth = result["oof"][:, column], Y[index, column] > 0.5
                    curve = curves[p][label][c]
                    curve["auroc"].append(auroc(torch, scores, truth))
                    curve["ridge_choice"].append([grid[b[column]] for b in result["chosen"]])
                    curve["ci95"].append(interval(weighted_auroc(torch, scores, truth, draws[c]).tolist()) if label == "contradicted" else None)
            for source in conditions:
                _, result = fitted[source]
                for target in conditions:
                    tindex = fitted[target][0]
                    scores = torch.zeros(len(tindex), dtype=torch.float64, device=device)
                    for model in result["models"]:
                        mask = folds[tindex] == model["fold"]
                        scores[mask] = ((X[tindex[mask]] - model["mean"]) / model["scale"]) @ model["weight"] + model["offset"]
                    transfer[p][source][target].append(auroc(torch, scores, Y[tindex, 0] > 0.5))
            for c in PREFIX_MATCHED:
                if p != "value" or c not in rows:
                    continue
                pairs = [(n, own[items[n]["source_id"]]) for n in rows[c] if items[n]["source_id"] in own]
                if pairs:
                    a, b = X[[x for x, _ in pairs]], X[[y for _, y in pairs]]
                    cosine = torch.nn.functional.cosine_similarity(a, b, dim=1)
                    prefix_check[p].setdefault(c, []).append({"mean": float(cosine.mean()), "min": float(cosine.min())})
            for c in conditions:
                index = torch.tensor(rows[c], device=device)
                choices = [b[0] for b in fitted[c][1]["chosen"]]
                best = max(set(choices), key=lambda g: (choices.count(g), g))
                d = direction(torch, X[index], Y[index], grid, best)
                directions[f"{p}/{c}/{layer}"] = {k: (v.cpu().float().numpy() if hasattr(v, "cpu") else v) for k, v in d.items()}
            print(json.dumps({"analysis": p, "layer": layer, "auroc": {c: round(curves[p]["contradicted"][c]["auroc"][-1], 3) for c in conditions}}), flush=True)
            del X
    summary = summarize(torch, items, rows, curves, transfer, oof_main, prefix_check, draws, n_layers, positions, conditions)
    oof_rows = [{"key": i["key"], "condition": i["condition"], "family_id": i["family_id"], "contradicted": i["contradicted"],
                 "correct": i["correct"], **{f"score_{p}": [round(v, 5) for v in oof_main[p][n].tolist()] for p in positions}}
                for n, i in enumerate(items)]
    return summary, oof_rows, directions


def summarize(torch, items, rows, curves, transfer, oof_main, prefix_check, draws, n_layers, positions, conditions) -> dict:
    middle = range(n_layers // 3, max(n_layers // 3 + 1, 2 * n_layers // 3))
    peaks, behaviour = {}, {}
    for p in positions:
        peaks[p], behaviour[p] = {}, {}
        for c in conditions:
            values = curves[p]["contradicted"][c]["auroc"]
            layer = max(range(n_layers), key=lambda l: (values[l], -l))
            peaks[p][c] = {"layer": layer, "auroc": values[layer], "ci95": curves[p]["contradicted"][c]["ci95"][layer],
                           "middle_third_mean": sum(values[l] for l in middle) / len(middle)}
            linked = outcome_link(torch, [items[n] for n in rows[c]], oof_main[p][rows[c]], draws[c].cpu(), layer, n_layers)
            if linked:
                behaviour[p][c] = linked
    checks = {p: {c: {"min_cosine": min(x["min"] for x in v), "mean_cosine": sum(x["mean"] for x in v) / len(v)}
                  for c, v in prefix_check[p].items()} for p in positions}
    return {"items": {c: len(rows[c]) for c in conditions}, "families": {c: len({items[n]["family_id"] for n in rows[c]}) for c in conditions},
            "curves": curves, "peaks": peaks, "transfer": transfer, "behaviour": behaviour, "prefix_matched_value_cosine": checks}


def outcome_link(torch, group: list[dict], scores, weights, peak: int, n_layers: int) -> dict | None:
    """Contradicted drafts the model fixed against those it did not: is the error less readable in the failures?"""
    supported = [n for n, i in enumerate(group) if not i["contradicted"]]
    fixed = [n for n, i in enumerate(group) if i["contradicted"] and i["correct"] is True]
    failed = [n for n, i in enumerate(group) if i["contradicted"] and i["correct"] is False]
    if len(fixed) < 10 or len(failed) < 10:
        return None

    def measures(layer, w=None):
        s = scores[:, layer]
        w = torch.ones(1, len(group), dtype=torch.float64) if w is None else w

        def against_supported(subset):
            index = torch.tensor(subset + supported)
            truth = torch.tensor([True] * len(subset) + [False] * len(supported))
            return weighted_auroc(torch, s[index], truth, w[:, index])

        contradicted = torch.tensor(fixed + failed)
        truth = torch.tensor([False] * len(fixed) + [True] * len(failed))
        detected = (s > 0.5).to(torch.float64)
        rate = lambda subset: (w[:, subset] * detected[subset]).sum(1) / w[:, subset].sum(1).clamp_min(1e-300)
        return {"auroc_fixed_vs_supported": against_supported(fixed), "auroc_failed_vs_supported": against_supported(failed),
                "auroc_failed_vs_fixed": weighted_auroc(torch, s[contradicted], truth, w[:, contradicted]),
                "detected_fixed": rate(fixed), "detected_failed": rate(failed)}

    per_layer = []
    for layer in range(n_layers):
        values = measures(layer)
        per_layer.append({k: round(float(v[0]), 4) for k, v in values.items()})
    point = {k: float(v[0]) for k, v in measures(peak).items()}
    boot = measures(peak, weights)
    gap = boot["detected_failed"] - boot["detected_fixed"]
    return {"n_fixed": len(fixed), "n_failed": len(failed), "per_layer": per_layer, "peak_layer": peak,
            "at_peak": {**point, "detected_failed_minus_fixed": point["detected_failed"] - point["detected_fixed"],
                        "ci95": {**{k: interval(v.tolist()) for k, v in boot.items()}, "detected_failed_minus_fixed": interval(gap.tolist())}}}
