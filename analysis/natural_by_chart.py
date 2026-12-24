"""Detection of the models' own misreadings within one chart type (Section 9).

    python analysis/natural_by_chart.py

Contradicted natural drafts are mostly pie charts and supported ones never are, so a pooled AUROC mixes detection with chart
type. Each chart type with both kinds of drafts gets its own AUROC, for the likelihood and for the probe at two-thirds depth.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import NATURAL, SAMPLES, SEED, interval, read_jsonl, run, stage_file


def auroc(scores, labels, weights) -> float:
    """Weighted Mann-Whitney AUROC; ties count one half."""
    pos, neg = labels, ~labels
    s_pos, s_neg, w_pos, w_neg = scores[pos], scores[neg], weights[pos], weights[neg]
    greater = (s_pos[:, None] > s_neg[None, :]) + 0.5 * (s_pos[:, None] == s_neg[None, :])
    return float((w_pos[:, None] * w_neg[None, :] * greater).sum() / (w_pos.sum() * w_neg.sum()))


def report(runs: Path, model: str) -> dict:
    items = read_jsonl(stage_file(runs, "natural-detection", model, "items.jsonl"))
    out = {}
    for chart in sorted({r["chart_type"] for r in items}):
        rows = [r for r in items if r["chart_type"] == chart]
        labels = np.array([r["contradicted"] for r in rows])
        if labels.all() or not labels.any():
            out[chart] = {"contradicted": int(labels.sum()), "supported": int((~labels).sum()), "auroc": None}
            continue
        families = sorted({r["family_id"] for r in rows})
        index = {f: n for n, f in enumerate(families)}
        fam = np.array([index[r["family_id"]] for r in rows])
        draws = np.random.default_rng(SEED).integers(0, len(families), size=(SAMPLES, len(families)))
        entry = {"contradicted": int(labels.sum()), "supported": int((~labels).sum())}
        for name in ("nll_read", "probe_gate"):
            scores = np.array([r[name] for r in rows], dtype=float)
            boot = []
            for d in draws:
                w = np.bincount(d, minlength=len(families))[fam].astype(float)
                if (w * labels).sum() and (w * ~labels).sum():
                    boot.append(auroc(scores, labels, w))
            entry[name] = {"auroc": round(auroc(scores, labels, np.ones(len(rows))), 4), "ci95": interval(boot)}
        out[chart] = entry
    return out


if __name__ == "__main__":
    run("natural_by_chart", __doc__, NATURAL, report)
