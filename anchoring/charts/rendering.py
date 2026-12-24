"""Draw one chart from its value table, with or without the printed values."""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

from .sampling import PALETTE

WIDTH, HEIGHT, DPI = 1200, 900, 150


def render(family: dict, view: int, path: Path, labeled: bool = True) -> dict:
    """Save the chart and return its hash and the text drawn on it.

    Without labels, axes, ticks, grid, period labels and the pie legend stay; only the printed values are hidden.
    """
    values_map = family["values"][view]
    labels, values = list(values_map), list(values_map.values())
    colors = [PALETTE[family["color_names"][label]] for label in labels]
    style = family["sampling"]["layout"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#59656B", "text.color": "#172B35", "axes.labelcolor": "#172B35", "xtick.color": "#43535E", "ytick.color": "#43535E"}):
        fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor="white")
        ax = fig.add_axes([0.12, 0.16, 0.82, 0.67])
        encoded = {}
        annotation_artists = []
        category_artists = []
        x = list(range(len(labels)))
        chart = family["chart_type"]
        if chart == "bar":
            if style == "horizontal":
                ax.set_position([0.22, 0.16, 0.72, 0.67])
                bars = ax.barh(x, values, color=colors, height=0.65)
                ax.invert_yaxis()
                ax.set_xlim(0, 60)
                ax.set_yticks(x, labels)
                ax.set_xticks(range(0, 61, 10))
                ax.xaxis.grid(True, color="#E1E7EB")
                for label, value, bar in zip(labels, values, bars, strict=True):
                    encoded[label] = float(bar.get_width())
                    annotation_artists.append(ax.annotate(f"{value}%", (value, bar.get_y() + bar.get_height() / 2), xytext=(7, 0), textcoords="offset points", va="center", fontsize=15))
                category_artists = ax.get_yticklabels()
                ax.set_xlabel("Share of total (%)", labelpad=14)
            else:
                bars = ax.bar(x, values, color=colors, width=0.65)
                ax.set_ylim(0, 60)
                ax.set_xticks(x, labels)
                ax.set_yticks(range(0, 61, 10))
                ax.yaxis.grid(True, color="#E1E7EB")
                for label, value, bar in zip(labels, values, bars, strict=True):
                    encoded[label] = float(bar.get_height())
                    annotation_artists.append(ax.annotate(f"{value}%", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=15))
                category_artists = ax.get_xticklabels()
                ax.set_ylabel("Share of total (%)", labelpad=14)
            ax.set_axisbelow(True)
        elif chart == "line":
            line, = ax.plot(x, values, color="#62737D", linewidth=2.2, zorder=2)
            ax.scatter(x, values, c=colors, marker="o" if style == "circle" else "D", s=105, edgecolors="white", linewidths=0.9, zorder=3)
            ax.set_xlim(-0.35, len(labels) - 0.65)
            ax.set_ylim(0, 60)
            ax.set_xticks(x, labels)
            ax.set_yticks(range(0, 61, 10))
            ax.yaxis.grid(True, color="#E1E7EB")
            ax.set_axisbelow(True)
            encoded = dict(zip(labels, map(float, line.get_ydata()), strict=True))
            for i, value in enumerate(values):
                annotation_artists.append(ax.annotate(f"{value}%", (i, value), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=15, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7}))
            ax.set_ylabel("Share of total (%)", labelpad=14)
            category_artists = ax.get_xticklabels()
        elif chart == "pie":
            ax.set_position([0.04, 0.12, 0.66, 0.72])
            rendered = ax.pie(values, colors=colors, startangle=style, counterclock=False, normalize=True, autopct=lambda percentage: f"{percentage:.0f}%", pctdistance=0.73, wedgeprops={"edgecolor": "white", "linewidth": 1.4}, textprops={"fontsize": 14, "color": "#172B35", "bbox": {"facecolor": "white", "edgecolor": "none", "pad": 0.8}})
            wedges = rendered[0]
            encoded = {label: float((wedge.theta2 - wedge.theta1) / 3.6) for label, wedge in zip(labels, wedges, strict=True)}
            annotation_artists = list(rendered[2])
            legend = ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.00, 0.5), frameon=False, fontsize=13, labelspacing=1.0, handlelength=1.2)
            category_artists = legend.get_texts()
            ax.set_aspect("equal")
        else:
            raise ValueError(f"Unknown chart type: {chart}")
        for artist in annotation_artists:
            artist.set_visible(labeled)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        regions = []
        for text in fig.findobj(Text):
            if not text.get_visible() or not text.get_text().strip():
                continue
            box = text.get_window_extent(renderer)
            if box.width <= 0 or box.height <= 0:
                continue
            if box.x0 < -0.5 or box.y0 < -0.5 or box.x1 > WIDTH + 0.5 or box.y1 > HEIGHT + 0.5:
                raise ValueError(f"Clipped text in {family['family_id']}: {text.get_text()}")
            regions.append({"text": text.get_text(), "box": [round(box.x0, 2), round(HEIGHT - box.y1, 2), round(box.x1, 2), round(HEIGHT - box.y0, 2)]})
        for group in (annotation_artists, category_artists):
            boxes = [artist.get_window_extent(renderer) for artist in group if artist.get_visible() and artist.get_text()]
            for i, box in enumerate(boxes):
                if any(box.overlaps(other) for other in boxes[i + 1:]):
                    raise ValueError(f"Overlapping annotations in {family['family_id']}")
        if any(abs(encoded[label] - values_map[label]) > 1e-3 for label in labels):
            raise ValueError("Rendered marks differ from the value table")
        if [int(artist.get_text().rstrip("%")) for artist in annotation_artists] != values:
            raise ValueError("Printed values differ from the value table")
        if not labeled and {region["text"] for region in regions} & {f"{value}%" for value in values}:
            raise ValueError("A printed value is still visible")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=DPI, facecolor="white", metadata={"Software": f"Matplotlib {matplotlib.__version__}"})
        plt.close(fig)
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "text_regions": regions}
