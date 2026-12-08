#!/usr/bin/env python3
"""Hero figure: figures/hero_v4flash.png

Left  : DeepSeek V4-Flash discovery steps per level, released CSV vs raw-trace rebuild,
        coloured by level position relative to the checkpoint resume level.
        Data: results/v4_flash_level_comparison.csv (written by plot_v4_flash_defect.py).
Right : discovery EMD to humans (lower = more human-like), paper/released CSV value vs.
        value rebuilt from raw traces, 95% cluster-bootstrap CIs.
        Data: results/released/{discovery_emd,bootstrap_emd}.csv, results/rebuilt/*.csv.

Usage (from space/):  python scripts/plot_hero.py
Needs only numpy + matplotlib.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent

# Okabe-Ito colour-blind-safe palette
C_BEFORE = "#D55E00"   # vermillion
C_AT = "#CC79A7"       # reddish purple
C_AFTER = "#0072B2"    # blue
C_NONE = "#999999"     # grey
C_REL = "#B8B8B8"      # released bars (light grey)
C_REB = "#0072B2"      # rebuilt bars (blue)
C_FLASH = "#D55E00"    # highlight

AGENT_LABEL = {
    "DDQN": "DDQN",
    "EfficientZero": "EfficientZero (+warm-up)",
    "EMPA": "EMPA",
    "DeepSeek-V3.2": "DeepSeek-V3.2",
    "DeepSeek V4-Pro": "DeepSeek V4-Pro",
    "DeepSeek V4-Flash": "DeepSeek V4-Flash",
    "Qwen3.5-9B": "Qwen3.5-9B",
    "Qwen3.5-27B": "Qwen3.5-27B",
    "Qwen3.5-35B": "Qwen3.5-35B",
    "Qwen3.5-122B": "Qwen3.5-122B",
    "Qwen3.5-397B": "Qwen3.5-397B",
}
RL = ["DDQN", "EfficientZero", "EMPA"]


def read_csv(p: Path) -> list[dict]:
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_emd(side: str) -> dict[str, tuple[float, float, float]]:
    rows = read_csv(ROOT / f"results/{side}/bootstrap_emd.csv")
    return {r["agent"]: (float(r["EMD"]), float(r["ci_lo"]), float(r["ci_hi"])) for r in rows}


def panel_left(ax, rows: list[dict]) -> None:
    solved = [r for r in rows if r["trace_disc_steps"] and r["released_disc_steps"]]
    lims = (8, 420)
    xx = np.logspace(np.log10(lims[0]), np.log10(lims[1]), 100)
    ax.plot(xx, xx, color="#333333", lw=1.4, zorder=1)
    ax.plot(xx, 2 * xx, color=C_BEFORE, lw=1.4, ls="--", alpha=0.85, zorder=1)
    ax.text(10.5, 8.6, "released = trace", color="#333333", fontsize=10.5, rotation=36,
            rotation_mode="anchor", ha="left", va="bottom")
    ax.text(10.5, 17.2, "released = 2 × trace", color=C_BEFORE, fontsize=10.5, rotation=36,
            rotation_mode="anchor", ha="left", va="bottom")

    cats = [
        ("after_resume", "after resume", C_AFTER, "s"),
        ("not_resumed", "run never resumed", C_NONE, "^"),
        ("at_resume", "at resume level", C_AT, "D"),
        ("before_resume", "before resume", C_BEFORE, "o"),
    ]
    counts = {}
    for key, _lab, col, mk in cats:
        sub = [r for r in solved if r["category"] == key]
        counts[key] = len(sub)
        x = np.array([float(r["trace_disc_steps"]) for r in sub])
        y = np.array([float(r["released_disc_steps"]) for r in sub])
        ax.scatter(x, y, c=col, marker=mk, s=44, alpha=0.9, edgecolors="white",
                   linewidths=0.6, zorder=3)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Discovery steps, raw traces (rebuilt)")
    ax.set_ylabel("Discovery steps, released CSV")
    ax.grid(True, which="major", ls=":", alpha=0.35)
    handles = [
        Line2D([], [], marker=mk, ls="", color=col, markeredgecolor="white", markersize=8,
               label=f"{lab} (n={counts[key]})")
        for key, lab, col, mk in cats[::-1]
    ]
    # n = number of SOLVED levels (a discovery time exists in both tables) at that position relative to
    # the checkpoint-resume level; all 64 solved V4-Flash levels are shown (37 + 10 + 11 + 6).
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.95,
              fontsize=10, title=f"V4-Flash solved levels (n={sum(counts.values())})", title_fontsize=10)
    ax.text(0.0, 1.1, "A  V4-Flash levels: released vs. traces",
            transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom")


def panel_right(ax, rel: dict, reb: dict) -> None:
    order = RL + sorted([a for a in rel if a not in RL], key=lambda a: reb[a][0])
    # V4-Flash first among LRMs for visibility? keep sorted by rebuilt value.
    n = len(order)
    ys = np.arange(n)[::-1].astype(float)
    h = 0.36
    xmax = 1.3
    for y, a in zip(ys, order):
        flash = a == "DeepSeek V4-Flash"
        for off, (val, lo, hi), col, hatch in (
            (+h / 2, rel[a], C_FLASH if flash else C_REL, None),
            (-h / 2, reb[a], C_REB, None),
        ):
            ax.barh(y + off, min(val, xmax), height=h, color=col, edgecolor="white", zorder=2)
            if val <= xmax:
                ax.errorbar(val, y + off, xerr=[[val - lo], [hi - val]], color="#222222",
                            lw=1.1, capsize=2.5, zorder=3, fmt="none")
            elif lo < xmax:
                ax.plot([lo, xmax], [y + off, y + off], color="#222222", lw=1.1, zorder=3)
        # value labels
        if a in RL[:2]:
            ax.text(xmax + 0.02, y + h / 2, f"{rel[a][0]:.2f}", va="center", fontsize=10, color="#555555")
            ax.text(xmax + 0.02, y - h / 2, f"{reb[a][0]:.2f}", va="center", fontsize=10, color=C_REB,
                    fontweight="bold")
        # break marks for clipped bars
        if rel[a][0] > xmax:
            for off in (+h / 2, -h / 2):
                ax.plot([xmax - 0.05, xmax + 0.01], [y + off - h * 0.5, y + off + h * 0.5],
                        color="white", lw=2.2, zorder=4)

    f = order.index("DeepSeek V4-Flash")
    yf = ys[f]
    ax.annotate(f"{rel['DeepSeek V4-Flash'][0]:.2f}  →  {reb['DeepSeek V4-Flash'][0]:.2f}",
                xy=(1.1, yf), xytext=(1.1, yf), fontsize=13, fontweight="bold", color=C_FLASH,
                va="center", ha="left", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_FLASH, lw=1.2))
    # shift annotation so it does not hide error bars: place right of the CI
    ax.set_yticks(ys)
    ax.set_yticklabels([AGENT_LABEL[a] for a in order], fontsize=11)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "DeepSeek V4-Flash":
            lab.set_fontweight("bold")
            lab.set_color(C_FLASH)
    ax.set_xlim(0, xmax + 0.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Discovery EMD to humans (lower = more human-like)")
    ax.text(0.97, 0.02, "DDQN / EZ bars cut at 1.3", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=9.5, color="#555555", style="italic")
    ax.grid(True, axis="x", ls=":", alpha=0.35)
    ax.set_axisbelow(True)
    ax.axhline(ys[len(RL) - 1] - 0.5, color="#BBBBBB", lw=0.8, ls="-")
    ax.legend(
        handles=[Patch(color=C_REL, label="Paper / released CSV"),
                 Patch(color=C_FLASH, label="Paper, V4-Flash"),
                 Patch(color=C_REB, label="Rebuilt")],
        loc="lower right", bbox_to_anchor=(1.01, 1.0), ncol=3, frameon=False, fontsize=9.5,
        handlelength=1.2, columnspacing=0.9, borderaxespad=0.2)
    ax.text(-0.42, 1.1, "B  Discovery EMD to humans (95% CI)",
            transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "figures/hero_v4flash.png")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 11.5, "axes.spines.top": False,
        "axes.spines.right": False, "font.family": "DejaVu Sans",
    })
    rows = read_csv(ROOT / "results/v4_flash_level_comparison.csv")
    rel, reb = load_emd("released"), load_emd("rebuilt")

    fig = plt.figure(figsize=(12, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.6, left=0.075, right=0.985,
                          top=0.84, bottom=0.13)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    panel_left(ax1, rows)
    panel_right(ax2, rel, reb)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
