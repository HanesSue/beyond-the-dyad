"""脚本共用的作图设置。

图写到 ``docs/assets/figures/``，每张图同时存 PDF（论文用）和
PNG（文档用）。分类颜色按固定顺序使用，最多三种；三种颜色两两
之间对色觉缺陷读者仍可区分，但对白底对比度不足 3:1，所以每个
系列都直接标注名称。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "assets" / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = (BLUE, ORANGE, AQUA)
NEUTRAL = "#9a9a9a"
INK, INK_SECONDARY = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
# 单栏与通栏宽度（英寸），对应 CogSci 论文模板的版面
COLUMN, FULL = 3.375, 7.0


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.titlesize": 8,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 7.5,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "lines.linewidth": 1.4,
            "lines.markersize": 4,
            "text.color": INK,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
        }
    )


def label(ax, text, x, y, **kwargs) -> None:
    """系列名称直接写在线旁，文字用正文颜色，旁边的线承担身份。"""
    ax.annotate(
        text,
        (x, y),
        color=INK,
        fontsize=6.5,
        va="center",
        **kwargs,
    )


def save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    stem = FIGURES / name
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"))
    plt.close(fig)
    return stem.with_suffix(".png")
