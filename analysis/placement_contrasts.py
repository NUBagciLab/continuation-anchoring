"""What separates the draft positions, on contradicted drafts (Section 3).

    python analysis/placement_contrasts.py

  boundary              own restart - own continue     same author; a new turn in place of continuing the reply
  role                  user turn - own restart        both a new reply; the draft in the user turn or the assistant turn
  attribution           other restart - own restart    both a new reply; only the stated author differs
  role_vs_other         user turn - other restart
  attribution_continue  other continue - own continue  both continued; only the stated author differs

Also, among recovered drafts, the share of replies that state the chart's values for both edited periods.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from common import ALL, SAMPLES, SEED, interval, read_json, read_jsonl, run, stage_file

CONDITIONS = ["own_continue", "other_continue", "own_restart", "other_restart", "user_neutral", "noevidence_continue"]
CONTRASTS = {"boundary": ("own_restart", "own_continue"), "role": ("user_neutral", "own_restart"),
             "attribution": ("other_restart", "own_restart"), "role_vs_other": ("user_neutral", "other_restart"),
             "attribution_continue": ("other_continue", "own_continue")}


def report(runs: Path, model: str) -> dict:
    rows = [r for r in read_jsonl(stage_file(runs, "placement", model, "scored.jsonl"))
            if r["error"] == "observation" and not r["prefix_supported"] and r["condition"] in CONDITIONS]
    families = sorted({r["family_id"] for r in rows})
    index = {f: i for i, f in enumerate(families)}
    by = defaultdict(lambda: (np.zeros(len(families)), np.zeros(len(families))))
    for r in rows:
        correct, count = by[r["condition"]]
        correct[index[r["family_id"]]] += r["correct"]
        count[index[r["family_id"]]] += 1
    recovery = {c: by[c][0].sum() / by[c][1].sum() for c in CONDITIONS}
    cells = read_json(stage_file(runs, "placement", model, "summary.json"))["generation"]["cells"]
    for c in CONDITIONS:
        if abs(cells[f"{c}/observation"]["recovery"] - recovery[c]) > 1e-9:
            raise ValueError(f"{model}, {c}: recovery differs from the placement summary")
    rng = np.random.default_rng(SEED)
    draws = [np.bincount(rng.integers(0, len(families), len(families)), minlength=len(families)) for _ in range(SAMPLES)]
    contrasts = {}
    for name, (a, b) in CONTRASTS.items():
        values = [(w @ by[a][0]) / (w @ by[a][1]) - (w @ by[b][0]) / (w @ by[b][1]) for w in draws]
        contrasts[name] = {"estimate": round(100 * (recovery[a] - recovery[b]), 1), "ci95": [round(100 * v, 1) for v in interval(values)]}
    values_written = {}
    for c in CONDITIONS[:5]:
        recovered = [r for r in rows if r["condition"] == c and r["correct"]]
        kinds = defaultdict(int)
        for r in recovered:
            kinds[r["restatement"]] += 1
        values_written[c] = {"recovered": len(recovered), **{k: round(100 * v / len(recovered), 1) for k, v in sorted(kinds.items())}}
    return {"recovery": {c: round(100 * v, 1) for c, v in recovery.items()}, "contrasts": contrasts, "values_written_when_recovered": values_written}


if __name__ == "__main__":
    run("placement_contrasts", __doc__, ALL, report)
