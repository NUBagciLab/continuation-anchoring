"""Figure 2: the probe's AUROC by relative depth, and its scores for supported, corrected and kept drafts at the gate's depth.

    python analysis/figure2.py                 from results/, into docs/figures/figure2.pdf

Pooled scores weigh each model equally. Drawn at the printed column width, with text set by pdflatex in the paper's font, so
it needs a LaTeX installation with the libertine package.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import QWEN, ROOT, read_json  # noqa: E402

GROUPS = [("supported", "#7f7f7f"), ("corrected", "#257DE0"), ("kept", "#C43C39")]
CONTROLS = [("contradicted", "noevidence_continue"), ("draft_view", "own_continue"), ("image_view", "own_continue"), ("random", "own_continue")]
GRID = np.linspace(0, 1, 101)
STYLE = {"font.family": "sans-serif", "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
         "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[sfdefault]{biolinum}\pdfsuppressptexinfo=-1",
         "axes.unicode_minus": False, "axes.labelpad": 2, "font.size": 7.6, "axes.titlesize": 8.2,
         "xtick.labelsize": 7.4, "ytick.labelsize": 7.4, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2}


def curves_by_depth(results: Path) -> tuple[np.ndarray, np.ndarray]:
    """AUROC on a common grid of relative depth: the contradiction probe per model, and every control of every model."""
    contradiction, controls = [], []
    for model in QWEN:
        summary = read_json(results / "probe" / model / "summary.json")
        curves, states = summary["curves"]["end"], summary["layers"]["states"]
        depth = np.arange(states) / (states - 1)
        contradiction.append(np.interp(GRID, depth, curves["contradicted"]["own_continue"]["auroc"]))
        controls += [np.interp(GRID, depth, curves[label][condition]["auroc"]) for label, condition in CONTROLS]
    return np.array(contradiction), np.array(controls)


def draw_depth(axis, contradiction: np.ndarray, controls: np.ndarray) -> None:
    axis.fill_between(GRID, contradiction.min(0), contradiction.max(0), color="#7B5BD6", alpha=0.25, lw=0)
    axis.plot(GRID, np.median(contradiction, 0), color="#7B5BD6", lw=1.1)
    axis.fill_between(GRID, controls.min(0), controls.max(0), color="#969696", alpha=0.35, lw=0)
    axis.axvline(2 / 3, color="#8f8f8f", lw=0.6, ls=(0, (2, 2)), zorder=0)
    axis.text(0.60, 0.945, "contradiction", color="#4F3A99", ha="right", va="top")
    axis.text(0.985, 0.585, "controls", color="#525252", ha="right", va="bottom")
    axis.text(0.69, 0.41, "gate", color="#5f5f5f", ha="left", va="bottom", fontsize=7)
    axis.set(xlim=(0, 1), ylim=(0.4, 1.03), xticks=[0, 0.5, 1], yticks=[0.5, 0.75, 1.0], xlabel="relative depth", ylabel="AUROC")
    axis.set_title("(a) Probe AUROC by layer", pad=3)


def draw_scores(axis, scores: dict) -> None:
    bins = np.linspace(-0.4, 1.4, 46)
    for group, color in GROUPS:
        per_model = [np.asarray(scores[model][group]) for model in QWEN]
        weights = np.concatenate([np.full(len(v), 1 / (len(v) * len(QWEN))) for v in per_model])
        density, _ = np.histogram(np.clip(np.concatenate(per_model), bins[0], bins[-1]), bins=bins, weights=weights)
        density /= np.diff(bins)
        axis.stairs(density, bins, color=color, lw=1.0, fill=False)
        axis.stairs(density, bins, color=color, alpha=0.18, fill=True)
    axis.axvline(0.5, color="#525252", lw=0.6, ls=(0, (3, 2)))
    top = axis.get_ylim()[1] * 1.22
    axis.text(0.0, top * 0.98, "supported", color="#525252", ha="center", va="top")
    axis.text(0.62, top * 0.98, "corrected", color="#257DE0", ha="left", va="top")
    axis.text(0.62, top * 0.85, "kept", color="#C43C39", ha="left", va="top")
    axis.set(xlim=(-0.5, 1.45), ylim=(0, top), xticks=[0, 0.5, 1], yticks=[], xlabel="probe score", ylabel="density")
    axis.set_title("(b) Scores at the gate's layer", pad=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/figures/figure2.pdf")
    args = parser.parse_args()
    plt.rcParams.update(STYLE)
    height = 1.55
    figure, (left, right) = plt.subplots(1, 2, figsize=(3.33, height))
    figure.subplots_adjust(left=0.118, right=0.992, wspace=0.17, bottom=0.305 / height, top=1 - 0.155 / height)
    draw_depth(left, *curves_by_depth(args.results))
    draw_scores(right, read_json(args.results / "analysis/probe_scores.json"))
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
