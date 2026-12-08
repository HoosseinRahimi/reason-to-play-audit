#!/usr/bin/env python3
"""Generate results/v4_flash_level_comparison.csv and figures/v4_flash_released_vs_trace.png.

Compares DeepSeek V4-Flash (copied-reasoning / elaborate) per-level discovery
steps and total level steps between the released summary CSV
(retained-episode-table.csv) and the raw gameplay traces, colored by level
position relative to meta.resumed_at_level (before / at / after / not resumed).

Usage (from space/):
  python scripts/plot_v4_flash_defect.py
  python scripts/plot_v4_flash_defect.py --from-csv   # re-plot from results/v4_flash_level_comparison.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compute_table(data_dir: Path, out_csv: Path) -> list[dict]:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check_lrm_steps as cls

    released_csv = data_dir / "results/behavioral/retained-episode-table.csv"
    flash_root = data_dir / "behavior/lrm/deepseek-v4-flash"

    rel_rows: dict[tuple[str, str, int], dict] = {}
    with released_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (
                r["model"] == "deepseek/deepseek-v4-flash"
                and r["rationale_mode"] == "copied-reasoning"
                and r["suggestion_level"] == "elaborate"
            ):
                key = (r["game"], r["cohort"], int(r["level"]))
                # For duplicated zelda_vgfmri3, keep 93n9qn3u (S3 source; identical L0-L5, L6=[46] incomplete)
                if key not in rel_rows or r["instance_id"] == "93n9qn3u":
                    st = json.loads(r["episode_steps"])
                    oc = json.loads(r["episode_outcomes"])
                    rel_rows[key] = {
                        "instance_id": r["instance_id"],
                        "total": sum(st),
                        "discovery": cls.compute_discovery(st, oc),
                        "n_eps": len(st),
                    }

    replay_files = sorted(flash_root.glob("*/copied-reasoning/elaborate/*/*.generative.replay.json.gz"))
    if not replay_files:
        raise FileNotFoundError(f"No V4-Flash copied-reasoning replay files found under {flash_root}")

    rows: list[dict] = []
    for p in replay_files:
        s = cls.extract_replay_summary(p)
        ral = s["resumed_at_level"]
        for lvl, info in sorted(s["levels"].items()):
            rel = rel_rows[(s["game"], s["cohort"], lvl)]
            if ral is None:
                cat = "not_resumed"
            elif lvl < ral:
                cat = "before_resume"
            elif lvl == ral:
                cat = "at_resume"
            else:
                cat = "after_resume"

            t_tot = info["total"]
            r_tot = rel["total"]
            t_disc = info["discovery"]
            r_disc = rel["discovery"]
            rows.append(
                {
                    "game": s["game"],
                    "cohort": s["cohort"],
                    "level": lvl,
                    "resumed_at_level": "" if ral is None else ral,
                    "rel_level_to_resume": "" if ral is None else (lvl - ral),
                    "category": cat,
                    "trace_total_steps": t_tot,
                    "released_total_steps": r_tot,
                    "total_ratio": round(r_tot / t_tot, 6) if t_tot else "",
                    "trace_disc_steps": "" if t_disc is None else t_disc,
                    "released_disc_steps": "" if r_disc is None else r_disc,
                    "disc_ratio": round(r_disc / t_disc, 6) if (t_disc and r_disc is not None) else "",
                    "trace_n_eps": len(info["steps"]),
                    "released_n_eps": rel["n_eps"],
                }
            )

    rows.sort(key=lambda r: (r["game"], r["cohort"], int(r["level"])))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} V4-Flash level rows to {out_csv}")
    return rows


def load_table(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["level"] = int(r["level"])
            r["resumed_at_level"] = int(r["resumed_at_level"]) if r["resumed_at_level"] != "" else None
            r["rel_level_to_resume"] = int(r["rel_level_to_resume"]) if r["rel_level_to_resume"] != "" else None
            r["trace_total_steps"] = int(r["trace_total_steps"])
            r["released_total_steps"] = int(r["released_total_steps"])
            r["total_ratio"] = float(r["total_ratio"])
            r["trace_disc_steps"] = int(r["trace_disc_steps"]) if r["trace_disc_steps"] != "" else None
            r["released_disc_steps"] = int(r["released_disc_steps"]) if r["released_disc_steps"] != "" else None
            r["disc_ratio"] = float(r["disc_ratio"]) if r["disc_ratio"] != "" else None
            rows.append(r)
    return rows


def make_figure(rows: list[dict], out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    cats = [
        ("before_resume", "Before resume level (lvl < resumed_at_level)", "#d62728", "o"),
        ("at_resume", "At resume level (lvl == resumed_at_level)", "#ff7f0e", "D"),
        ("after_resume", "After resume level (lvl > resumed_at_level)", "#1f77b4", "s"),
        ("not_resumed", "Not resumed (zelda_vgfmri3)", "#2ca02c", "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=220)

    # Panel A: Released vs Trace discovery steps (64 solved levels)
    solved = [r for r in rows if r["trace_disc_steps"] is not None and r["released_disc_steps"] is not None]
    lims = [8, 420]
    xx = np.logspace(np.log10(lims[0]), np.log10(lims[1]), 200)
    ax1.plot(xx, xx, color="#444444", linestyle="-", linewidth=1.2, label="1x (exact match)", zorder=1)
    ax1.plot(xx, 2 * xx, color="#d62728", linestyle="--", linewidth=1.1, alpha=0.8, label="2x (doubled pre-resume)", zorder=1)

    rng = np.random.default_rng(42)
    for cat_key, label, color, marker in cats:
        sub = [r for r in solved if r["category"] == cat_key]
        x = np.array([r["trace_disc_steps"] for r in sub], dtype=float)
        y = np.array([r["released_disc_steps"] for r in sub], dtype=float)
        # tiny deterministic multiplicative jitter (<=1.5%) only to separate identical points
        jx = x * (1.0 + rng.uniform(-0.012, 0.012, size=len(x)))
        jy = y * (1.0 + rng.uniform(-0.012, 0.012, size=len(y)))
        ax1.scatter(
            jx, jy,
            c=color, marker=marker, s=48, alpha=0.88,
            edgecolors="white", linewidths=0.6,
            label=f"{label} (n={len(sub)})", zorder=3,
        )

    # Annotate the two extreme episode-merging outliers at resume level
    for r in solved:
        if r["game"] == "chase" and r["cohort"] == "vgfmri3" and r["level"] == 3:
            ax1.annotate(
                "chase_v3 L3\n(317 -> 120, 0.38x)",
                xy=(r["trace_disc_steps"], r["released_disc_steps"]),
                xytext=(155, 58),
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8),
                fontsize=8, color="#333333",
            )
        if r["game"] == "chase" and r["cohort"] == "vgfmri4" and r["level"] == 3:
            ax1.annotate(
                "chase_v4 L3\n(113 -> 280, 2.48x)",
                xy=(r["trace_disc_steps"], r["released_disc_steps"]),
                xytext=(42, 310),
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8),
                fontsize=8, color="#333333",
            )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("Raw trace discovery steps (rebuilt)")
    ax1.set_ylabel("Released CSV discovery steps (retained-episode-table.csv)")
    ax1.set_title("A. Discovery steps: Released CSV vs. Raw Traces (n=64 solved)")
    ax1.grid(True, which="major", linestyle=":", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Ratio (released / trace) vs (level - resumed_at_level) for all 11 resumed runs
    resumed_rows = [r for r in rows if r["category"] != "not_resumed"]
    ax2.axhline(1.0, color="#444444", linestyle="-", linewidth=1.1, zorder=1)
    ax2.axhline(2.0, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
    ax2.axvline(0.0, color="#ff7f0e", linestyle=":", linewidth=1.2, alpha=0.85, zorder=1)

    for cat_key, label, color, marker in cats[:3]:
        sub = [r for r in resumed_rows if r["category"] == cat_key and r["disc_ratio"] is not None]
        rx = np.array([r["rel_level_to_resume"] for r in sub], dtype=float)
        rx_jit = rx + rng.uniform(-0.18, 0.18, size=len(rx))
        ry = np.array([r["disc_ratio"] for r in sub], dtype=float)
        short_lbl = cat_key.replace("_", " ")
        ax2.scatter(
            rx_jit, ry,
            c=color, marker=marker, s=46, alpha=0.88,
            edgecolors="white", linewidths=0.6,
            label=f"Discovery ratio ({short_lbl}, n={len(sub)})", zorder=3,
        )

    # Also mark the 1 unsolved at_resume and 7 unsolved after_resume total-step ratios as hollow squares
    unsolved_res = [r for r in resumed_rows if r["disc_ratio"] is None]
    if unsolved_res:
        ux = np.array([r["rel_level_to_resume"] for r in unsolved_res], dtype=float) + rng.uniform(-0.14, 0.14, size=len(unsolved_res))
        uy = np.array([r["total_ratio"] for r in unsolved_res], dtype=float)
        ax2.scatter(
            ux, uy, facecolors="none", edgecolors="#555555", marker="o", s=42,
            linewidths=1.1, label=f"Unsolved levels (total-step ratio=1.0, n={len(unsolved_res)})", zorder=2,
        )

    ax2.set_xticks(range(-7, 6))
    ax2.set_ylim(0.15, 2.7)
    ax2.set_xlabel("Level relative to checkpoint resume (level - resumed_at_level)")
    ax2.set_ylabel("Released / Trace step ratio")
    ax2.set_title("B. Corruption localized to pre-resume & resume levels (11/12 runs)")
    ax2.grid(True, linestyle=":", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8)

    fig.suptitle(
        "DeepSeek V4-Flash Defect: Pre-Resume Doubling (2x) & Episode Merging in Released CSV\n"
        "(Discovery EMD shifts from 0.647 in defective CSV -> 0.331 rebuilt from raw traces)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved figure to {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--csv", type=Path, default=Path("results/v4_flash_level_comparison.csv"))
    ap.add_argument("--out", type=Path, default=Path("figures/v4_flash_released_vs_trace.png"))
    ap.add_argument("--from-csv", action="store_true", help="Re-plot from existing CSV without reading raw replays")
    args = ap.parse_args()

    if not args.from_csv and (args.data_dir / "behavior/lrm/deepseek-v4-flash").exists():
        compute_table(args.data_dir, args.csv)
    rows = load_table(args.csv)
    make_figure(rows, args.out)


if __name__ == "__main__":
    main()
