"""The probe gate at other error rates (Table 4, 5% errors, and Section 6).

    python analysis/gate_error_rates.py

The drafts of gate_probe.py are reweighted so that a fraction p of them is contradicted: each contradicted draft weighs p over
the number of contradicted drafts, each supported draft 1 - p over the number of supported ones.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import WITH_PIXTRAL, interval, run
from gate_probe import family_weights, gate_rows

ERROR_RATES = (0.05, 0.10, 0.50)


def report(runs: Path, model: str) -> dict:
    _, rows = gate_rows(runs, model)
    col = lambda name: np.array([float(r[name]) for r in rows])
    contradicted, flag = col("contradicted").astype(bool), col("flag").astype(bool)
    counts, _ = family_weights(rows, 20261113)
    out = {}
    for p in ERROR_RATES:
        def weighted(values, w):
            norm = lambda m: m / m.sum(-1, keepdims=True)
            return (p * norm(w * contradicted) * values).sum(-1) + ((1 - p) * norm(w * ~contradicted) * values).sum(-1)
        point = lambda values: float(weighted(values, np.ones(len(rows))))
        accuracy = {name: point(col(name)) for name in ("plain", "always", "gated")}
        tokens = {name: point(col(f"{name}_tokens")) for name in ("plain", "wait", "gated")}
        flagged = point(flag.astype(float))
        tpr, fpr = float(flag[contradicted].mean()), float(flag[~contradicted].mean())
        out[str(p)] = {
            "accuracy": {k: round(100 * v, 4) for k, v in accuracy.items()},
            "gated_minus_always": {"estimate": round(100 * (accuracy["gated"] - accuracy["always"]), 2),
                                   "ci95": [round(100 * x, 2) for x in interval(weighted(col("gated") - col("always"), counts))]},
            "tokens": {k: round(v, 1) for k, v in tokens.items()},
            "extra_tokens_over_plain": {"always": round(tokens["wait"] - tokens["plain"], 1), "gated": round(tokens["gated"] - tokens["plain"], 1)},
            "extra_token_saving_vs_always": round(1 - (tokens["gated"] - tokens["plain"]) / (tokens["wait"] - tokens["plain"]), 4),
            "flagged": round(100 * flagged, 2),
            "precision": round(100 * p * tpr / flagged, 2) if flagged else None,
            "tpr": round(100 * tpr, 2), "fpr": round(100 * fpr, 2),
        }
    return out


if __name__ == "__main__":
    run("gate_error_rates", __doc__, WITH_PIXTRAL, report)
