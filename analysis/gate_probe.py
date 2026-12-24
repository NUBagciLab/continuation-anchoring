"""The probe gate with half of the drafts contradicted (Table 4, 50% errors), and the user-minus-own gap (Section 3).

    python analysis/gate_probe.py

"Wait," is added only where the out-of-fold probe score at two-thirds depth exceeds 0.5. Accuracy, retention and tokens for no
recheck (plain), "Wait," on every draft (always) and the gate, with family-bootstrap intervals for the differences.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import SAMPLES, SEED, WITH_PIXTRAL, interval, read_json, read_jsonl, run, stage_file


def gate_rows(runs: Path, model: str) -> tuple[int, list[dict]]:
    """Per draft: the gate's flag, and outcome and tokens of the plain reply, the reply after "Wait," and the gated one."""
    state = 2 * read_json(stage_file(runs, "probe", model, "summary.json"))["layers"]["states"] // 3
    items = {r["key"]: r for r in read_jsonl(stage_file(runs, "probe", model, "items.jsonl"))}
    scores = {r["key"]: r["score_end"][state] for r in read_jsonl(stage_file(runs, "probe", model, "oof_scores.jsonl"))}
    wait = {r["placement_id"]: r for r in items.values() if r["condition"] == "wait_inline"}
    plain_tokens = {r["id"]: r["new_tokens"] for r in read_jsonl(stage_file(runs, "placement", model, "scored.jsonl"))}
    wait_tokens = {r["placement_id"]: r["new_tokens"] for r in read_jsonl(stage_file(runs, "strategies", model, "greedy_scored.jsonl"))
                   if r["condition"] == "wait_inline"}
    rows = []
    for key, own in items.items():
        if own["condition"] != "own_continue":
            continue
        w = wait.get(key)
        if w is None or own["correct"] is None or w["correct"] is None:
            continue
        rows.append({"key": key, "family": own["family_id"], "contradicted": own["contradicted"], "flag": scores[key] > 0.5,
                     "plain": own["correct"], "always": w["correct"], "plain_tokens": plain_tokens[key], "wait_tokens": wait_tokens[key]})
    for r in rows:
        r["gated"] = r["always"] if r["flag"] else r["plain"]
        r["gated_tokens"] = r["wait_tokens"] if r["flag"] else r["plain_tokens"]
    return state, rows


def family_weights(rows: list[dict], seed: int) -> tuple[np.ndarray, int]:
    """[samples, rows]: how often each row's family was drawn; and the number of families."""
    families = sorted({r["family"] for r in rows})
    index = {f: n for n, f in enumerate(families)}
    draws = np.random.default_rng(seed).integers(0, len(families), size=(SAMPLES, len(families)))
    counts = np.stack([np.bincount(d, minlength=len(families)) for d in draws])
    return counts[:, np.array([index[r["family"]] for r in rows])], len(families)


def report(runs: Path, model: str) -> dict:
    state, rows = gate_rows(runs, model)
    col = lambda name: np.array([float(r[name]) for r in rows])
    supported = np.array([not r["contradicted"] for r in rows])
    outcome = {name: col(name) for name in ("plain", "always", "gated")}
    weights, families = family_weights(rows, SEED)

    def mean(values, mask=None):
        w = weights if mask is None else weights * mask
        return (w * values).sum(1) / w.sum(1)

    gap = read_json(stage_file(runs, "placement", model, "summary.json"))["contrasts_correct"]["contradicted/observation/user_minus_own"]
    result = {"user_minus_own": gap, "state": state, "n": len(rows), "families": families, "flagged": round(float(col("flag").mean()), 4)}
    for name, values in outcome.items():
        result[f"accuracy_{name}"] = round(float(values.mean()), 4)
        result[f"retention_{name}"] = round(float(values[supported].mean()), 4)
    for a, b in (("gated", "always"), ("gated", "plain")):
        change = outcome[a] - outcome[b]
        result[f"accuracy_{a}_minus_{b}"] = {"estimate": round(float(change.mean()), 4), "ci95": interval(mean(change))}
        result[f"retention_{a}_minus_{b}"] = {"estimate": round(float(change[supported].mean()), 4), "ci95": interval(mean(change, supported))}
    tokens = {name: col(f"{name}_tokens") for name in ("plain", "wait", "gated")}
    result["mean_tokens"] = {name: round(float(v.mean()), 1) for name, v in tokens.items()}
    result["gated_token_saving_vs_always"] = round(float(1 - tokens["gated"].mean() / tokens["wait"].mean()), 4)
    result["extra_tokens_over_plain"] = {"always": round(float((tokens["wait"] - tokens["plain"]).mean()), 1),
                                         "gated": round(float((tokens["gated"] - tokens["plain"]).mean()), 1)}
    return result


if __name__ == "__main__":
    run("gate_probe", __doc__, WITH_PIXTRAL, report)
