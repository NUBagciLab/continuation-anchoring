"""Tables 1-5 of the paper in Markdown, computed from the result summaries.

    python analysis/paper_tables.py                 from results/, into docs/paper_tables.md
    python analysis/paper_tables.py --results runs --out runs/paper_tables.md
"""
from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from common import ALL, NAMES, QWEN, ROOT, WITH_PIXTRAL, read_json

STEERED = ["qwen3-vl-8b", "internvl3.5-8b", "qwen3-vl-4b"]


def rounded(value: float | None, digits: int = 0) -> str:
    if value is None:
        return "–"
    # Exact ties round up, as in the paper: 6.5 is 7.
    return str(Decimal(f"{value:.6f}").quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def markdown(title: str, header: list[str], rows: list[list[str]]) -> str:
    line = lambda cells: "| " + " | ".join(cells) + " |"
    return "\n".join([f"## {title}", "", line(header), line(["---"] + ["---:"] * (len(header) - 1)), *map(line, rows), ""])


def table_1(results: Path) -> str:
    columns = ["own_continue", "other_continue", "own_restart", "other_restart", "user_neutral", "noevidence_continue"]
    rows = []
    for m in ALL:
        generation = read_json(results / "placement" / m / "summary.json")["generation"]
        rows.append([NAMES[m], str(generation["families"])] + [rounded(100 * generation["cells"][f"{c}/observation"]["recovery"]) for c in columns])
    return markdown("Table 1. Recovery (%) of planted misreadings for each draft position",
                    ["Model", "Families", "Own", "Other", "Restart", "Other restart", "User", "No image"], rows)


def table_2(results: Path) -> str:
    columns = ["own_std", "user_std", "forced", "own_C", "user_C", "wait_C", "hmm_inline", "actually_inline", "wait_std"]
    rows = []
    for m in QWEN:
        cells = read_json(results / "later-cuts" / m / "summary.json")["cells"]
        rows.append([NAMES[m]] + [rounded(cells.get(f"{c}/recovery", {}).get("rate")) for c in columns])
    return markdown("Table 2. Recovery (%) on the 200-family subset",
                    ["Model", "Own", "User", "Forced", "Own, calculation follows", "User, calculation follows", "Wait, calculation follows",
                     "Hmm", "Actually", "Wait"], rows)


def table_3(results: Path) -> str:
    columns = ["own_continue", "sample_majority", "sample_pass_at_8", "think_inline", "cue_generic", "wait_inline", "reflect_wait"]
    tokens = ["own_continue", "sample_continue", "sample_continue", "think_inline", "cue_generic", "wait_inline", "reflect_wait"]
    summaries = {m: read_json(results / "strategies" / m / "summary.json") for m in WITH_PIXTRAL}
    rows = [[NAMES[m]] + [rounded(100 * s["contrasts"][f"contradicted/observation/level:{c}"]["estimate"]) for c in columns] for m, s in summaries.items()]
    mean = lambda c: sum(summaries[m]["token_costs"][f"{c}/observation/contradicted"]["mean_generated_tokens"] for m in QWEN) / len(QWEN)
    rows.append(["Mean tokens, first seven models"] + [rounded(mean(c)) for c in tokens])
    return markdown("Table 3. Recovery (%) with extra test-time compute", ["Model", "Own", "maj@8", "pass@8", "Think", "Check", "Wait", "Reflect"], rows)


def table_4(results: Path) -> str:
    rates, likelihood = (read_json(results / "analysis" / f"{name}.json") for name in ("gate_error_rates", "gate_likelihood"))
    rows = []
    for m in WITH_PIXTRAL:
        half, few = rates[m]["0.5"]["accuracy"], rates[m]["0.05"]["accuracy"]
        extra = rates[m]["0.05"]["extra_tokens_over_plain"]
        rows.append([NAMES[m]] + [rounded(half[k], 1) for k in ("plain", "always", "gated")] + [rounded(few[k], 1) for k in ("plain", "always", "gated")]
                    + [rounded(likelihood[m]["supported_flagged_0.01"]["0.05"]["accuracy"]["nll_gated"], 1), rounded(extra["always"], 1), rounded(extra["gated"], 1)])
    return markdown("Table 4. Accuracy (%) with 50% or 5% of drafts contradicted, and extra tokens per draft at 5%",
                    ["Model", "Plain, 50%", "Always, 50%", "Gated, 50%", "Plain, 5%", "Always, 5%", "Gated, 5%", "NLL gate, 5%",
                     "Extra tokens, always", "Extra tokens, gated"], rows)


def table_5(results: Path) -> str:
    metrics = {m: read_json(results / "mediation" / m / "summary.json")["metrics"] for m in STEERED}
    rows = [[name] + [rounded(100 * metrics[m][key]["recovery"]) for m in STEERED] for name, key in (
        ("none", "none"), ("Wait", "wait"), ("remove v_A", "ablate_A_value"), ("remove v_A, Wait", "wait_ablate_A_value"), ("add v_C (no cue)", "C"))]
    return markdown("Table 5. Recovery (%) after removing the contradiction direction v_A or adding the recheck direction v_C",
                    ["Intervention"] + [NAMES[m] for m in STEERED], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/paper_tables.md")
    args = parser.parse_args()
    intro = ("# Tables of the paper\n\nGenerated by `python analysis/paper_tables.py` from the summaries in [results/](../results). The same results with 95% "
             "intervals are in [supplement.pdf](supplement.pdf).\n\n")
    args.out.write_text(intro + "\n".join(build(args.results) for build in (table_1, table_2, table_3, table_4, table_5)), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
