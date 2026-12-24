"""The likelihood gate (Table 4, NLL): "Wait," only where the likelihood of the edited values flags the draft.

    python analysis/gate_likelihood.py

The flag comes from the likelihood stage: a threshold on the negative log-likelihood, set on the supported drafts of the other
folds so that 1% (or 5%) of them are flagged. Same drafts, outcomes and tokens as gate_probe.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import WITH_PIXTRAL, read_jsonl, run, stage_file
from gate_probe import gate_rows


def at_rate(model_rows: list[dict], flags: dict, fpr: str) -> dict:
    rows = [r for r in model_rows if r["key"] in flags]
    col = lambda name: np.array([float(r[name]) for r in rows])
    contradicted = col("contradicted").astype(bool)
    flag = np.array([flags[r["key"]][f"nll_flag_{fpr}"] for r in rows])
    gated = np.where(flag, col("always"), col("plain"))
    gated_tokens = np.where(flag, col("wait_tokens"), col("plain_tokens"))
    weighted = lambda values, p: p * values[contradicted].mean() + (1 - p) * values[~contradicted].mean()
    out = {"n": len(rows), "tpr": round(100 * float(flag[contradicted].mean()), 2), "fpr": round(100 * float(flag[~contradicted].mean()), 2)}
    for p in (0.5, 0.05):
        accuracy = {"plain": 100 * weighted(col("plain"), p), "always": 100 * weighted(col("always"), p), "nll_gated": 100 * weighted(gated, p)}
        extra = {"always": weighted(col("wait_tokens") - col("plain_tokens"), p), "nll_gated": weighted(gated_tokens - col("plain_tokens"), p)}
        flagged = weighted(flag.astype(float), p)
        out[str(p)] = {"accuracy": {k: round(v, 4) for k, v in accuracy.items()}, "extra_tokens": {k: round(v, 1) for k, v in extra.items()},
                       "flagged": round(100 * flagged, 2), "precision": round(100 * p * flag[contradicted].mean() / flagged, 2) if flagged else None}
    return out


def report(runs: Path, model: str) -> dict:
    _, rows = gate_rows(runs, model)
    flags = {r["key"]: r for r in read_jsonl(stage_file(runs, "likelihood", model, "items_labeled.jsonl"))}
    return {f"supported_flagged_{fpr}": at_rate(rows, flags, fpr) for fpr in ("0.01", "0.05")}


if __name__ == "__main__":
    run("gate_likelihood", __doc__, WITH_PIXTRAL, report)
