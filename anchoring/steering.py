"""Steering vectors: does a direction read from the hidden state make the model correct a contradicted draft?

The family split, vectors, choice of configuration and outcome summaries. Vectors are differences of class means, estimated
on development families only; stages/steering.py adds them to the residual stream or projects them out of it.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

import numpy as np

from .classifiers import auroc, condition_layer, direction, family_draws, family_folds, weighted_auroc
from .files import CONFIGS, hash_order, read_json
from .scoring import average, interval

WAIT = re.compile(r"\bwait\b", re.I)
MODES = ("last", "persistent")


def load_settings() -> dict:
    return read_json(CONFIGS / "steering.json")


def candidate_states(settings: dict, decoder_layers: int) -> list[int]:
    """The states at which steering is tried, from relative depths."""
    return sorted({min(decoder_layers - 1, max(1, round(depth * decoder_layers))) for depth in settings["depths"]})


def split(items: list[dict], settings: dict) -> dict:
    """Development families (vectors, gate, sweep) and held-out test families; whole families only."""
    seed = settings["seed"]
    families = sorted({i["family_id"] for i in items if i["condition"] == "own_continue"})
    folds = family_folds(families, settings["folds"], seed)
    dev = hash_order((f for f in families if folds[f] in settings["dev_folds"]), seed)
    held = hash_order((f for f in families if folds[f] not in settings["dev_folds"]), seed)
    return {"dev": sorted(dev), "sweep": sorted(dev[:settings["sweep"]["families"]]), "test": sorted(held[:settings["test_families"]])}


def feature_items(items: list[dict], parts: dict) -> list[dict]:
    """Every own_continue item (the fixed-versus-failed classifier and the gate need all families); other conditions on dev only."""
    dev = set(parts["dev"])
    return [i for i in items if i["condition"] == "own_continue" or i["family_id"] in dev]


def generation_records(items: list[dict], records: dict[str, dict], condition: str, families: list[str]) -> list[dict]:
    """The placement-stage records behind one condition's items, for the given families."""
    chosen = set(families)
    return [records[i["placement_id"]] for i in sorted(items, key=lambda i: i["key"]) if i["condition"] == condition and i["family_id"] in chosen]


# ---------------------------------------------------------------- vectors (numpy, float64)

def unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if not norm > 0:
        raise ValueError("Zero vector")
    return v / norm


def mean_difference(X: np.ndarray, positive: np.ndarray) -> np.ndarray:
    if positive.all() or not positive.any():
        raise ValueError("Both classes are needed")
    return X[positive].mean(0) - X[~positive].mean(0)


def paired_difference(X: np.ndarray, families: list[str], fixed: list[bool]) -> tuple[np.ndarray | None, int]:
    """Mean over families of h(fixed) - h(failed); only families with both outcomes count, so family difficulty cancels."""
    groups = defaultdict(lambda: {True: [], False: []})
    for n, (family, outcome) in enumerate(zip(families, fixed)):
        groups[family][bool(outcome)].append(n)
    pairs = [X[g[True]].mean(0) - X[g[False]].mean(0) for g in groups.values() if g[True] and g[False]]
    return (np.mean(pairs, axis=0) if pairs else None), len(pairs)


def without(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """v with its component along u removed, rescaled to the norm of v."""
    direction_u = unit(u)
    rest = v - (v @ direction_u) * direction_u
    return unit(rest) * np.linalg.norm(v)


def orthonormal(vectors: list[np.ndarray]) -> np.ndarray:
    """[d, k] orthonormal basis of the span; nearly dependent vectors are dropped."""
    q, r = np.linalg.qr(np.stack(vectors, 1))
    diagonal = np.abs(np.diag(r))
    return q[:, diagonal > 1e-6 * diagonal.max()]


def random_unit(d: int, seed: int) -> np.ndarray:
    return unit(np.random.default_rng(seed).standard_normal(d))


ABLATIONS = ("A", "A_end", "A_value", "random")


def ablation_bases(vectors: dict, condition: str, state: int) -> dict[str, np.ndarray]:
    """[d, k] orthonormal columns per ablation: the contradiction direction at the last prompt token and at the
    edited values together, each alone, and a random plane."""
    return {"A": vectors[f"ablate/{condition}/{state}"],
            "A_end": unit(vectors[f"A/{condition}/end/{state}"])[:, None],
            "A_value": unit(vectors[f"A/{condition}/value/{state}"])[:, None],
            "random": vectors[f"ablate_random/{state}"]}


def cosine(a, b) -> float | None:
    if a is None or b is None or not (np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0):
        return None
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------- features (classifiers in torch)

def contradiction_curves(torch, rows: list[int], items: list[dict], load, n_states: int, positions: list[str], settings: dict, device) -> dict:
    """Grouped cross-validated contradiction AUROC per state on a subset (development families, five sub-folds)."""
    families = [items[n]["family_id"] for n in rows]
    sub = family_folds(families, settings["folds"], settings["seed"])
    folds = torch.tensor([sub[f] for f in families], device=device)
    Y = torch.tensor([[float(items[n]["contradicted"])] for n in rows], dtype=torch.float64, device=device)
    curves = {p: [] for p in positions}
    for p in positions:
        for state in range(n_states):
            X = torch.from_numpy(np.asarray(load(p, state))[rows]).to(device=device, dtype=torch.float64)
            curves[p].append(round(auroc(torch, condition_layer(torch, X, Y, folds, settings["ridge_grid"], settings["folds"])["oof"][:, 0], Y[:, 0] > 0.5), 4))
    return curves


def analyse_features(torch, items: list[dict], load, n_states: int, parts: dict, settings: dict, device) -> tuple[dict, dict, dict]:
    """Vectors per state, the fixed-versus-failed classifier, the contradiction gate, geometry and development curves."""
    grid, seed = settings["ridge_grid"], settings["seed"]
    dev, test = set(parts["dev"]), set(parts["test"])
    rows = lambda keep: [n for n, i in enumerate(items) if keep(i)]
    own_dev = rows(lambda i: i["condition"] == "own_continue" and i["family_id"] in dev)
    user_dev = rows(lambda i: i["condition"] == "user_neutral" and i["family_id"] in dev)
    wait_dev = rows(lambda i: i["condition"] == "wait_inline" and i["family_id"] in dev)
    next_dev = rows(lambda i: i["condition"] == "next_inline" and i["family_id"] in dev)
    own_test = rows(lambda i: i["condition"] == "own_continue" and i["family_id"] in test)
    outcomes = rows(lambda i: i["condition"] == "own_continue" and i["contradicted"] and i["correct"] is not None)
    paired_dev = [n for n in outcomes if items[n]["family_id"] in dev]
    if not (own_dev and user_dev and wait_dev and next_dev and own_test):
        raise ValueError("Missing development or test items")
    wait_source = [items[n]["source_id"] for n in wait_dev]
    if sorted(wait_source) != sorted(items[n]["source_id"] for n in next_dev):
        raise ValueError("'Wait,' and 'Next,' items must extend the same drafts")
    contradicted = np.array([i["contradicted"] for i in items])

    # Fixed versus failed among contradicted own_continue drafts, every family, five grouped folds.
    family_list = sorted({items[n]["family_id"] for n in outcomes})
    folds_all = family_folds(family_list, settings["folds"], seed)
    fold_tensor = torch.tensor([folds_all[items[n]["family_id"]] for n in outcomes], device=device)
    fixed = torch.tensor([[float(items[n]["correct"])] for n in outcomes], dtype=torch.float64, device=device)
    index = {f: k for k, f in enumerate(family_list)}
    draws = family_draws(torch, torch.tensor([index[items[n]["family_id"]] for n in outcomes], device=device), len(family_list),
                         settings["bootstrap_samples"], seed)
    fixed_curves = {}

    # The gate: a contradiction classifier fit on development own_continue items, scored on test own_continue items.
    dev_families = [items[n]["family_id"] for n in own_dev]
    sub = family_folds(dev_families, settings["folds"], seed)
    dev_folds = torch.tensor([sub[f] for f in dev_families], device=device)
    dev_labels = torch.tensor([[float(items[n]["contradicted"])] for n in own_dev], dtype=torch.float64, device=device)
    test_labels = torch.tensor([items[n]["contradicted"] for n in own_test], device=device)
    states = candidate_states(settings, n_states - 1)
    gate, gate_report = {}, {}

    vectors, geometry = {}, []
    for p in ("end", "value"):
        fixed_curves[p] = []
        for state in range(n_states):
            raw = np.asarray(load(p, state))
            X = raw.astype(np.float64)
            for condition, subset in (("own_continue", own_dev), ("user_neutral", user_dev)):
                vectors[f"A/{condition}/{p}/{state}"] = mean_difference(X[subset], contradicted[subset])
            Xt = torch.from_numpy(raw[outcomes]).to(device=device, dtype=torch.float64)
            fixed_curves[p].append(auroc(torch, condition_layer(torch, Xt, fixed, fold_tensor, grid, settings["folds"])["oof"][:, 0], fixed[:, 0] > 0.5))
            if p != "end":
                continue
            # Same drafts in the same order for both phrases, so the difference of means is the mean paired difference.
            vectors[f"C/{state}"] = X[wait_dev].mean(0) - X[next_dev].mean(0)
            vectors[f"next/{state}"] = X[next_dev].mean(0) - X[own_dev].mean(0)
            b, pairs = paired_difference(X[paired_dev], [items[n]["family_id"] for n in paired_dev], [items[n]["correct"] for n in paired_dev])
            if b is not None:
                vectors[f"B/{state}"] = b
            a = vectors[f"A/own_continue/end/{state}"]
            geometry.append({"state": state, "median_norm_h": float(np.median(np.linalg.norm(X[own_dev], axis=1))),
                             "norm_A": float(np.linalg.norm(a)), "norm_C": float(np.linalg.norm(vectors[f"C/{state}"])),
                             "norm_next": float(np.linalg.norm(vectors[f"next/{state}"])), "norm_B": None if b is None else float(np.linalg.norm(b)),
                             "B_pairs": pairs, "cos_A_C": cosine(a, vectors[f"C/{state}"]), "cos_A_next": cosine(a, vectors[f"next/{state}"]),
                             "cos_C_next": cosine(vectors[f"C/{state}"], vectors[f"next/{state}"]),
                             "cos_A_own_user": cosine(a, vectors[f"A/user_neutral/end/{state}"]), "cos_B_A": cosine(b, a),
                             "cos_B_C": cosine(b, vectors[f"C/{state}"])})
            if state in states:
                Xd = torch.from_numpy(raw[own_dev]).to(device=device, dtype=torch.float64)
                chosen = [b_[0] for b_ in condition_layer(torch, Xd, dev_labels, dev_folds, grid, settings["folds"])["chosen"]]
                best = max(set(chosen), key=lambda g: (chosen.count(g), g))
                fit = direction(torch, Xd, dev_labels, grid, best)
                Xs = torch.from_numpy(raw[own_test]).to(device=device, dtype=torch.float64)
                scores = ((Xs - fit["mean"]) / fit["scale"]) @ fit["weight_standardized"] + fit["offset"]
                gate[str(state)] = {items[n]["key"]: round(float(s), 5) for n, s in zip(own_test, scores.tolist())}
                flagged = scores > 0.5
                gate_report[str(state)] = {"ridge": grid[best], "test_auroc": auroc(torch, scores, test_labels),
                                           "flagged_contradicted": float(flagged[test_labels].double().mean()),
                                           "flagged_supported": float(flagged[~test_labels].double().mean())}
    # State 0 is the token embedding: every prompt ends on the same token there, so nothing is steered or ablated at it.
    for state in range(1, n_states):
        for condition in ("own_continue", "user_neutral"):
            vectors[f"ablate/{condition}/{state}"] = orthonormal([vectors[f"A/{condition}/end/{state}"], vectors[f"A/{condition}/value/{state}"]])
        d = vectors[f"C/{state}"].shape[0]
        vectors[f"ablate_random/{state}"] = orthonormal([random_unit(d, seed + 7919 * state + k) for k in (1, 2)])
        c = vectors[f"C/{state}"]
        vectors[f"C_perp_A/{state}"] = without(c, vectors[f"A/own_continue/end/{state}"])
        vectors[f"minus_C/{state}"] = -c
        vectors[f"next_scaled/{state}"] = unit(vectors[f"next/{state}"]) * np.linalg.norm(c)
        for k in range(2):
            vectors[f"random_{k}/{state}"] = random_unit(d, seed + 104729 * (k + 1) + state) * np.linalg.norm(c)

    end = fixed_curves["end"]
    peak = max(range(n_states), key=lambda s: (end[s] if end[s] == end[s] else -1, -s))
    Xp = torch.from_numpy(np.asarray(load("end", peak))[outcomes]).to(device=device, dtype=torch.float64)
    oof = condition_layer(torch, Xp, fixed, fold_tensor, grid, settings["folds"])["oof"][:, 0]
    ci = interval(weighted_auroc(torch, oof, fixed[:, 0] > 0.5, draws).tolist())
    pairs = max(g["B_pairs"] for g in geometry)
    rule = settings["vector_B"]
    report = {
        "items": {"own_dev": len(own_dev), "user_dev": len(user_dev), "wait_dev": len(wait_dev), "next_dev": len(next_dev),
                  "own_test": len(own_test), "contradicted_with_outcome": len(outcomes), "paired_dev": len(paired_dev)},
        "fixed_vs_failed": {"auroc": {p: [round(v, 4) for v in c] for p, c in fixed_curves.items()}, "peak_end_state": peak,
                            "peak_end_auroc": end[peak], "peak_end_ci95": ci, "n_fixed": int(fixed.sum()), "n_failed": int(len(outcomes) - fixed.sum()),
                            "within_family_pairs_dev": pairs,
                            "use_B": bool(ci and ci[0] > rule["min_auroc_ci_low"] and pairs >= rule["min_pairs"])},
        "geometry": geometry, "gate": gate_report, "candidate_states": states,
        "dev_contradiction_auroc": {c: contradiction_curves(torch, subset, items, load, n_states, ["end", "value"], settings, device)
                                    for c, subset in (("own_continue", own_dev), ("user_neutral", user_dev))},
    }
    return vectors, report, gate


# ---------------------------------------------------------------- configurations and outcomes

def sweep_configs(settings: dict, states: list[int], vectors: list[str]) -> list[dict]:
    configs = [{"name": "none", "vector": None}]
    for vector in vectors:
        for state in states:
            for mode in MODES:
                for alpha in settings["sweep"]["modes"][mode]:
                    configs.append({"name": f"{vector}_{mode}_s{state}_a{alpha:g}", "vector": vector, "state": state, "mode": mode, "alpha": alpha})
    return configs


def metrics(rows: list[dict]) -> dict:
    """Recovery, retention, their mean, and signs that steering broke the reply."""
    bad = [r for r in rows if not r["prefix_supported"]]
    good = [r for r in rows if r["prefix_supported"]]
    recovery, retention = average(r["correct"] for r in bad), average(r["correct"] for r in good)
    return {"n": len(rows), "contradicted": len(bad), "supported": len(good), "recovery": recovery, "retention": retention,
            "balanced": None if recovery is None or retention is None else (recovery + retention) / 2,
            "parsed": average(r["final_answer"] is not None and not r["truncated"] for r in rows),
            "truncated": average(bool(r["truncated"]) for r in rows),
            "doubt": average(bool(r.get("doubt")) for r in rows),
            "literal_wait": average(bool(r.get("literal_wait")) for r in rows) if all("literal_wait" in r for r in rows) else None,
            "repeats_draft_answer": average(r["repeats_prefix_answer"] for r in bad),
            "mean_new_tokens": average(r.get("new_tokens") or 0 for r in rows)}


def select(results: dict[str, dict], configs: list[dict], min_parsed: float) -> dict:
    """Per vector: highest balanced accuracy among configurations that keep answers parseable.

    Ties go to the last-token mode, then the weaker push, then the earlier state.
    """
    chosen = {}
    for vector in sorted({c["vector"] for c in configs if c["vector"]}):
        candidates = [c for c in configs if c["vector"] == vector and results[c["name"]]["balanced"] is not None]
        valid = [c for c in candidates if results[c["name"]]["parsed"] >= min_parsed]
        pool = valid or candidates
        best = min(pool, key=lambda c: (-round(results[c["name"]]["balanced"], 9), MODES.index(c["mode"]), c["alpha"], c["state"]))
        chosen[vector] = {**best, "parseable": bool(valid), "sweep": results[best["name"]]}
    return chosen


def gated(steered: list[dict], base: list[dict], scores: dict[str, float]) -> list[dict]:
    """The steered outcome where the gate flags the draft, the unsteered one elsewhere."""
    other = {r["id"]: r for r in base}
    if set(other) != {r["id"] for r in steered}:
        raise ValueError("Gated rows need the same drafts")
    return [{**(r if scores[r["id"]] > 0.5 else other[r["id"]]), "gated_on": scores[r["id"]] > 0.5} for r in steered]


def compare(rows: dict[str, list[dict]], base: str, samples: int, seed: int) -> dict:
    """Each configuration minus the baseline on the same drafts: recovery, retention, balanced. Whole families are resampled."""
    cells = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for name, group in rows.items():
        for r in group:
            cell = cells[r["family_id"]][(name, bool(r["prefix_supported"]))]
            cell[0] += float(r["correct"])
            cell[1] += 1
    families = [dict(v) for _, v in sorted(cells.items())]

    def rate(sampled, name, supported):
        total = sum(f.get((name, supported), (0, 0))[1] for f in sampled)
        return sum(f.get((name, supported), (0, 0))[0] for f in sampled) / total if total else None

    def differences(sampled, name):
        out = {}
        for supported, measure in ((False, "recovery"), (True, "retention")):
            a, b = rate(sampled, name, supported), rate(sampled, base, supported)
            out[measure] = None if a is None or b is None else a - b
        out["balanced"] = None if None in out.values() else (out["recovery"] + out["retention"]) / 2
        return out

    names = [n for n in rows if n != base]
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(samples):
        sampled = rng.choices(families, k=len(families))
        for name in names:
            for measure, value in differences(sampled, name).items():
                draws[(name, measure)].append(value)
    result = {}
    for name in names:
        point = differences(families, name)
        result[name] = {measure: {"estimate": value, "ci95": interval(draws[(name, measure)])}
                        for measure, value in point.items()}
    return result


def same_drafts(rows: dict[str, list[dict]]) -> None:
    """Configurations are compared on identical drafts only."""
    keys = {name: sorted(r["id"] for r in group) for name, group in rows.items()}
    if len({tuple(v) for v in keys.values()}) > 1:
        raise ValueError(f"Configurations cover different drafts: {Counter(len(v) for v in keys.values())}")
