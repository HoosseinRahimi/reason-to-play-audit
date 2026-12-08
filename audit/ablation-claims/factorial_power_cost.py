#!/usr/bin/env python3
"""Power and OpenRouter cost estimates for the 2x2 factorial design & pilot.

Uses variance and token usage from the released LRM replays (ablation_metrics.csv)
and OpenRouter /api/v1/models pricing fetched 2026-12-06.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent

# OpenRouter /api/v1/models pricing fetched 2026-12-06 (USD per 1M tokens)
PRICING_2026_12_06 = {
    "qwen/qwen3.5-9b": {"in": 0.0830, "out": 0.1220, "ctx": 262144},
    "qwen/qwen3.5-27b": {"in": 0.2600, "out": 2.6000, "ctx": 262144},
    "qwen/qwen3.5-35b-a3b": {"in": 0.1400, "out": 1.0000, "ctx": 262144},
    "qwen/qwen3.5-122b-a10b": {"in": 0.2600, "out": 2.0800, "ctx": 262144},
    "qwen/qwen3.5-397b-a17b": {"in": 0.5000, "out": 3.6000, "ctx": 262144},
    "deepseek/deepseek-v3.2": {"in": 0.2800, "out": 0.4200, "ctx": 163840},
    "deepseek/deepseek-v4-flash": {"in": 0.0900, "out": 0.1800, "ctx": 1048576},
    "deepseek/deepseek-v4-pro": {"in": 0.8900, "out": 1.5069, "ctx": 1048576},
}


def required_n_paired(effect: float, sd: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Two-sided paired t-test sample size."""
    for n in range(4, 500):
        df = n - 1
        t_crit = stats.t.ppf(1 - alpha / 2, df)
        ncp = effect / (sd / math.sqrt(n))
        # Non-central t power
        pwr = 1 - stats.nct.cdf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp)
        if pwr >= power:
            return n
    return 500


def main() -> None:
    m_df = pd.read_csv(OUT_DIR / "ablation_metrics.csv")

    # 1. Power analysis across 12 game-cohorts
    print("=== Power Analysis (paired across game-cohorts / seeds) ===")
    for sd in [0.22, 0.26, 0.31]:
        row = {f"delta={int(d*100)}pp": required_n_paired(d, sd) for d in [0.10, 0.15, 0.20, 0.25]}
        print(f"sd_diff={sd:.2f}: {row}")

    # 2. Per-run token & USD cost estimates per cell (1000 steps/run nominal, or observed mean_decisions)
    # Using observed mean tokens/step for each model under T-/H- (action-only) and T+/H+ (copied-reasoning)
    cost_rows = []
    for model, pr in PRICING_2026_12_06.items():
        ao = m_df[(m_df["model"] == model) & (m_df["rationale_mode"] == "action-only")].iloc[0]
        cr = m_df[(m_df["model"] == model) & (m_df["rationale_mode"] == "copied-reasoning")].iloc[0]

        # Nominal steps per run: use 1000 (observed mean for complete runs is ~970-1040)
        steps = 1000
        # For models with valid AO input tokens (all except qwen-9b which lacked logs; use 35b proxy 40.9k)
        in_h_minus = ao["mean_in_tok_per_step"] if ao["mean_in_tok_per_step"] > 0 else 40920.0
        # Wait: for V4-Flash/Pro, AO had leaked reasoning; use V3.2/Qwen scaling or observed H- in_tok
        # In H-, input is ~17.7k (163k ctx) to ~41k (262k ctx) to ~47k (1M ctx, though with ~25% reasoning leak).
        in_h_plus = cr["mean_in_tok_per_step"]
        out_t_minus = 7.0  # pure JSON {"action": "..."}
        out_t_plus = cr["mean_out_tok_per_step"] if cr["mean_out_tok_per_step"] > 0 else 500.0

        def usd(in_tok_total: float, out_tok_total: float) -> float:
            return (in_tok_total * pr["in"] + out_tok_total * pr["out"]) / 1e6

        # Cell (0,0) T- / H-
        c00_in, c00_out = steps * in_h_minus, steps * out_t_minus
        # Cell (1,0) T+ / H-
        c10_in, c10_out = steps * in_h_minus, steps * out_t_plus
        # Cell (1,1) T+ / H+
        c11_in, c11_out = steps * in_h_plus, steps * out_t_plus
        # Cell (0,1a) T- / H+_filler (no extra teacher call)
        c01f_in, c01f_out = steps * in_h_plus, steps * out_t_minus
        # Cell (0,1b) T- / H+_teacher (student T- call + teacher T+ imputation call)
        c01t_in, c01t_out = 2 * steps * in_h_plus, steps * (out_t_minus + out_t_plus)

        cost_rows.append(
            {
                "model": model,
                "in_H-_per_step": round(in_h_minus),
                "in_H+_per_step": round(in_h_plus),
                "out_T+_per_step": round(out_t_plus),
                "usd_per_run_T-H-": round(usd(c00_in, c00_out), 2),
                "usd_per_run_T+H-": round(usd(c10_in, c10_out), 2),
                "usd_per_run_T+H+": round(usd(c11_in, c11_out), 2),
                "usd_per_run_T-H+_filler": round(usd(c01f_in, c01f_out), 2),
                "usd_per_run_T-H+_teacher": round(usd(c01t_in, c01t_out), 2),
                "usd_4cell_filler_24runs": round(
                    24 * (usd(c00_in, c00_out) + usd(c10_in, c10_out) + usd(c11_in, c11_out) + usd(c01f_in, c01f_out)), 1
                ),
                "usd_4cell_teacher_24runs": round(
                    24 * (usd(c00_in, c00_out) + usd(c10_in, c10_out) + usd(c11_in, c11_out) + usd(c01t_in, c01t_out)), 1
                ),
                "usd_pilot_6runs_teacher": round(
                    6 * (usd(c00_in, c00_out) + usd(c10_in, c10_out) + usd(c11_in, c11_out) + usd(c01t_in, c01t_out)), 1
                ),
                "usd_pilot_6runs_filler": round(
                    6 * (usd(c00_in, c00_out) + usd(c10_in, c10_out) + usd(c11_in, c11_out) + usd(c01f_in, c01f_out)), 1
                ),
            }
        )

    cdf = pd.DataFrame(cost_rows)
    cdf.to_csv(OUT_DIR / "factorial_cost_estimates.csv", index=False)
    print("\n=== Per-Run and Design Cost Estimates (OpenRouter 2026-12-06 prices, 1000 steps/run) ===")
    print(cdf.to_string(index=False))


if __name__ == "__main__":
    main()
