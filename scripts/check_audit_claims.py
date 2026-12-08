#!/usr/bin/env python3
"""Independent Check 4 helper: Verify controls, Table S0a V4-Flash provenance,
and the 1600-step capability curve (DEFINITIONS.md 4.5d) omitted by RESULTS.md.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance

RELEASED_CSV = Path("data/results/behavioral/retained-episode-table.csv")
REBUILT_WARMUP_CSV = Path("out/episodes_rebuilt_ez_warmup.csv")


def load_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["agent_type"] == "empa2":
                continue
            r["level"] = int(r["level"])
            r["steps_list"] = json.loads(r["episode_steps"])
            r["outcomes_list"] = json.loads(r["episode_outcomes"])
            rows.append(r)
    return rows


def disc_steps(steps: list[int], outs: list[str]) -> int | None:
    c = 0
    for s, o in zip(steps, outs):
        c += s
        if o == "win":
            return c
    return None


def mastered(outs: list[str], req: int = 2) -> bool:
    st = 0
    for o in outs:
        if o == "win":
            st += 1
            if st >= req:
                return True
        else:
            st = 0
    return False


def censored_discovery(rows: list[dict]) -> list[tuple[dict, int | None]]:
    grouped = defaultdict(list)
    for r in rows:
        key = (
            r["agent_type"],
            r["model"],
            r["rationale_mode"],
            r["suggestion_level"],
            r["instance_id"],
            r["game"],
            r["cohort"],
        )
        grouped[key].append(r)
    out = []
    for key, inst_rows in grouped.items():
        by_lvl = {r["level"]: r for r in inst_rows if r["level"] <= 8}
        first_fail = None
        for lvl in range(9):
            if first_fail is not None and lvl > first_fail:
                continue
            r = by_lvl.get(lvl)
            if r is None:
                first_fail = lvl
                continue
            d = disc_steps(r["steps_list"], r["outcomes_list"])
            out.append((r, d))
            if not mastered(r["outcomes_list"], 2):
                first_fail = lvl
    return out


def main() -> None:
    rel = load_csv(RELEASED_CSV)
    reb = load_csv(REBUILT_WARMUP_CSV)

    # 1. Verify controls on V4-Flash EMD
    rel_obs = censored_discovery(rel)
    human_rel = np.log1p([d for r, d in rel_obs if r["model"] == "Human" and d is not None])
    flash_rel = np.log1p([
        d for r, d in rel_obs
        if r["model"] == "deepseek/deepseek-v4-flash"
        and r["rationale_mode"] == "copied-reasoning"
        and r["suggestion_level"] == "elaborate"
        and d is not None
    ])
    flash_drop_93n = np.log1p([
        d for r, d in rel_obs
        if r["model"] == "deepseek/deepseek-v4-flash"
        and r["rationale_mode"] == "copied-reasoning"
        and r["suggestion_level"] == "elaborate"
        and r["instance_id"] != "93n9qn3u"
        and d is not None
    ])
    flash_drop_z8u = np.log1p([
        d for r, d in rel_obs
        if r["model"] == "deepseek/deepseek-v4-flash"
        and r["rationale_mode"] == "copied-reasoning"
        and r["suggestion_level"] == "elaborate"
        and r["instance_id"] != "z8u8dz54"
        and d is not None
    ])
    reb_obs = censored_discovery(reb)
    flash_reb = np.log1p([
        d for r, d in reb_obs
        if r["model"] == "deepseek/deepseek-v4-flash"
        and r["rationale_mode"] == "copied-reasoning"
        and r["suggestion_level"] == "elaborate"
        and d is not None
    ])
    print("=== 1. FLASH CONTROLS (vs released Human) ===")
    print(f"Released Flash as-shipped:       {wasserstein_distance(human_rel, flash_rel):.6f} (n={len(flash_rel)})")
    print(f"Released Flash drop 93n9qn3u:    {wasserstein_distance(human_rel, flash_drop_93n):.6f} (n={len(flash_drop_93n)})")
    print(f"Released Flash drop z8u8dz54:    {wasserstein_distance(human_rel, flash_drop_z8u):.6f} (n={len(flash_drop_z8u)})")
    print(f"Rebuilt Flash vs released Human: {wasserstein_distance(human_rel, flash_reb):.6f} (n={len(flash_reb)})")

    # 2. Check Table S0a V4-Flash cells: released vs rebuilt
    print("\n=== 2. TABLE S0a V4-FLASH CELLS (paper p.31 vs released vs rebuilt) ===")
    paper_s0a_flash = {
        "bait": ("94%", 76, 61, 106),
        "chase": ("80%", 86, 46, 124),
        "helper": ("91%", 120, 99, 149),
        "lemmings": ("82%", 168, 158, 185),
        "zelda": ("91%", 54, 49, 68),
        "plaqueattack": ("83%", 142, 121, 170),
        "avoidgeorge": ("50%", 200, 200, 200),
    }
    for label, obs_list in [("released", rel_obs), ("released_dedup", [x for x in rel_obs if x[0]["instance_id"] != "93n9qn3u"]), ("rebuilt", reb_obs)]:
        print(f"-- {label} --")
        for g in ["bait", "chase", "helper", "lemmings", "zelda", "plaqueattack", "avoidgeorge"]:
            sub = [
                (r, d) for r, d in obs_list
                if r["model"] == "deepseek/deepseek-v4-flash"
                and r["rationale_mode"] == "copied-reasoning"
                and r["suggestion_level"] == "elaborate"
                and r["game"] == g
            ]
            wins = [d for _, d in sub if d is not None]
            rate = 100.0 * len(wins) / len(sub) if sub else 0.0
            med = float(np.median(wins)) if wins else float("nan")
            q1, q3 = (float(np.percentile(wins, 25)), float(np.percentile(wins, 75))) if wins else (float("nan"), float("nan"))
            p_rate, pm, pq1, pq3 = paper_s0a_flash[g]
            print(f"  {g:13s}: {rate:5.1f}% ({len(wins)}/{len(sub)}) med={med:5.1f} ({q1:.1f}-{q3:.1f}) | paper={p_rate} / {pm} ({pq1}-{pq3})")

    # 3. Capability curve at 1600 steps (check DEFINITIONS.md 4.5d)
    print("\n=== 3. CAPABILITY CURVE AT 1600 STEPS (DEFINITIONS.md 4.5d) ===")
    for name, src in [("rebuilt+warmup", reb), ("released", rel)]:
        print(f"-- {name} --")
        grouped = defaultdict(list)
        for r in src:
            key = (r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"])
            grouped[key].append(r)
        agent_levels = defaultdict(list)
        for key, inst_rows in grouped.items():
            agent_type, model, rm, sl, _, _, _ = key
            if agent_type == "llm" and (rm, sl) != ("copied-reasoning", "elaborate"):
                continue
            by_lvl = {r["level"]: r for r in inst_rows if r["level"] <= 8}
            cum = 0
            xs, ys = [0], [0]
            for lvl in range(9):
                r = by_lvl.get(lvl)
                if r is None:
                    break
                mast = False
                streak = 0
                for s, o in zip(r["steps_list"], r["outcomes_list"]):
                    cum += s
                    if o == "win":
                        streak += 1
                        if streak >= 2:
                            mast = True
                            xs.append(cum)
                            ys.append(lvl + 1)
                            break
                    else:
                        streak = 0
                if not mast:
                    xs.append(cum)
                    ys.append(lvl)
                    break
            if len(xs) > 1:
                idx = np.searchsorted(xs, 1600, side="right") - 1
                idx = max(0, min(idx, len(ys) - 1))
                agent_levels[model].append(ys[idx])
        for m, vals in sorted(agent_levels.items(), key=lambda kv: -np.mean(kv[1])):
            print(f"  {m:30s}: mean_lvl@1600={np.mean(vals):.3f} (n_traj={len(vals)})")


if __name__ == "__main__":
    main()
