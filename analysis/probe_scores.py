"""The out-of-fold probe scores behind Figure 2b: own_continue drafts at the gate's depth, grouped by outcome.

    python analysis/probe_scores.py
"""
from __future__ import annotations

import json
from pathlib import Path

from common import QWEN, read_json, run, stage_file


def report(runs: Path, model: str) -> dict:
    state = 2 * read_json(stage_file(runs, "probe", model, "summary.json"))["layers"]["states"] // 3
    groups = {"supported": [], "corrected": [], "kept": []}
    with stage_file(runs, "probe", model, "oof_scores.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["condition"] == "own_continue":
                group = "supported" if not row["contradicted"] else "corrected" if row["correct"] else "kept"
                groups[group].append(round(row["score_end"][state], 5))
    return {"state": state, **groups}


if __name__ == "__main__":
    run("probe_scores", __doc__, QWEN, report)
