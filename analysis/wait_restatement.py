"""What the replies that "Wait," recovers write (Section 7).

    python analysis/wait_restatement.py

The share of recovered contradicted drafts whose reply gives the chart's values for both edited periods (chart), for some of
them (mixed), the planted values again (sibling), other values (other) or no value (none).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from common import WITH_PIXTRAL, read_jsonl, run, stage_file


def report(runs: Path, model: str) -> dict:
    rows = [r for r in read_jsonl(stage_file(runs, "strategies", model, "greedy_scored.jsonl"))
            if r["condition"] == "wait_inline" and r["error"] == "observation" and not r["prefix_supported"] and r["correct"]]
    kinds = Counter(r["restatement"] for r in rows)
    return {"recovered": len(rows), **{k: round(100 * v / len(rows), 1) for k, v in sorted(kinds.items())}}


if __name__ == "__main__":
    run("wait_restatement", __doc__, WITH_PIXTRAL, report)
