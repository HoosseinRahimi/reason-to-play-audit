#!/usr/bin/env python3
"""Audit D & E: Execution medians/EMDs (§3.2), Human zero-keypress & subject-clustering
effects on discovery/execution/solve-rates, and sensitivity across variants.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", SPACE_ROOT / "out"))
OUT_DIR = Path(__file__).resolve().parent
RELEASED_CSV = DATA_DIR / "results/behavioral/retained-episode-table.csv"
REBUILT_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"
HUMAN_INV_CSV = OUT_DIR / "human_full_cell_inventory.csv"

GAMES_4 = {"bait", "chase", "helper", "lemmings"}


def load_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["agent_type"] == "empa2":
                continue
            r["level"] = int(r["level"])
            r["steps"] = json.loads(r["episode_steps"])
            r["outs"] = json.loads(r["episode_outcomes"])
            rows.append(r)
    return rows


def compute_disc(steps: list[int], outs: list[str]) -> int | None:
    c = 0
    for s, o in zip(steps, outs):
        c += s
        if o == "win":
            return c
    return None


def has_consec_wins(outs: list[str], req: int = 2) -> bool:
    st = 0
    for o in outs:
        if o == "win":
            st += 1
            if st >= req:
                return True
        else:
            st = 0
    return False


def compute_exec(steps: list[int], outs: list[str], trunc_after_2_consec: bool = False) -> list[int]:
    found_first = False
    streak = 0
    ex = []
    for s, o in zip(steps, outs):
        if o == "win":
            if found_first:
                ex.append(s)
            else:
                found_first = True
            streak += 1
            if trunc_after_2_consec and streak >= 2:
                break
        else:
            streak = 0
    return ex


def agent_key(r: dict) -> str:
    if r["agent_type"] == "llm":
        return f"{r['model']}|{r['rationale_mode']}|{r['suggestion_level']}"
    return r["model"]


def main() -> None:
    rel = load_csv(RELEASED_CSV)
    reb = load_csv(REBUILT_CSV)

    # 1. Execution test across variants to see if ANY reproduces 45-88 / 0.39-0.96 / EZ 40 (0.42)
    print("=== 1. EXECUTION MEDIANS & EMDs ACROSS DEFINITIONS ===")
    variants = [
        ("released_lvl08_allpostwins", rel, 8, False, False),
        ("released_alllvls_allpostwins", rel, None, False, False),
        ("released_lvl08_trunc2win", rel, 8, True, False),
        ("rebuilt_lvl08_allpostwins", reb, 8, False, False),
        ("rebuilt_alllvls_allpostwins", reb, None, False, False),
        ("rebuilt_lvl08_trunc2win", reb, 8, True, False),
        ("rebuilt_lvl08_censored_only", reb, 8, False, True),
    ]

    exec_records = []
    for vname, src, lmax, trunc, cens_only in variants:
        by_agent = defaultdict(list)
        if cens_only:
            # group by instance and stop after first_fail
            grouped = defaultdict(list)
            for r in src:
                grouped[(r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"])].append(r)
            for _, inst_rows in grouped.items():
                by_lvl = {r["level"]: r for r in inst_rows if r["level"] <= 8}
                for lvl in range(9):
                    r = by_lvl.get(lvl)
                    if r is None:
                        break
                    ak = agent_key(r)
                    by_agent[ak].extend(compute_exec(r["steps"], r["outs"], trunc))
                    if not has_consec_wins(r["outs"], 2):
                        break
        else:
            for r in src:
                if lmax is not None and r["level"] > lmax:
                    continue
                by_agent[agent_key(r)].extend(compute_exec(r["steps"], r["outs"], trunc))

        h_vals = np.log1p(by_agent["Human"])
        print(f"\n-- Variant: {vname} (Human n={len(h_vals)}, med={np.median(by_agent['Human']):.1f}) --")
        for ak in sorted(by_agent):
            if "minimal" in ak or "prompted" in ak or "action-only" in ak:
                continue
            vals = by_agent[ak]
            med = float(np.median(vals))
            q1, q3 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
            emd = float(wasserstein_distance(h_vals, np.log1p(vals))) if ak != "Human" else 0.0
            print(f"  {ak:55s}: n={len(vals):5d}, med={med:5.1f} ({q1:5.1f}-{q3:5.1f}), EMD={emd:.3f}")
            exec_records.append({
                "variant": vname, "agent": ak, "n": len(vals),
                "median": med, "q1": q1, "q3": q3, "emd_log1p": round(emd, 4),
            })

        # Also check per-instance macro median (in case 88 is macro over instances or games!)
        if vname in ("released_lvl08_allpostwins", "rebuilt_lvl08_allpostwins"):
            print(f"  [Check per-game macro exec median for {vname}]:")
            by_ag_game = defaultdict(lambda: defaultdict(list))
            for r in src:
                if r["level"] <= 8:
                    by_ag_game[agent_key(r)][r["game"]].extend(compute_exec(r["steps"], r["outs"], trunc))
            for ak in sorted(by_ag_game):
                if "|copied-reasoning|elaborate" not in ak and ak not in ("Human", "EMPA", "EfficientZero", "DDQN"):
                    continue
                gmeds = [float(np.median(v)) for v in by_ag_game[ak].values() if v]
                print(f"    {ak:55s}: macro7_med={np.mean(gmeds):.1f} (per-game meds={[round(x,1) for x in gmeds]})")

    with (OUT_DIR / "execution_variants.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exec_records[0].keys()))
        w.writeheader()
        w.writerows(exec_records)

    # 2. Human 0-step & clustering & missingness impact on Discovery EMD and Execution
    print("\n=== 2. HUMAN CLUSTERING, ZERO-KEYPRESS, MISSINGNESS & 4-GAME SUBSET EFFECTS ===")
    # Extract observed discovery values per agent under PC (rebuilt + warmup)
    def get_disc_samples(rows, lmax=8, censor=True, include_ez_warm=True, drop_sub01=False, clamp_human_zero=False, drop_zero_step_wins=False, games_filter=None):
        grouped = defaultdict(list)
        for r in rows:
            if games_filter and r["game"] not in games_filter:
                continue
            if drop_sub01 and r["agent_type"] == "human" and r["instance_id"] == "sub-01":
                continue
            grouped[(r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"])].append(r)

        samples = defaultdict(list)
        human_by_subj = defaultdict(list)
        for key, inst_rows in grouped.items():
            at, model, rm, sl, iid, game, cohort = key
            if at == "llm" and (rm, sl) != ("copied-reasoning", "elaborate"):
                continue
            warm = sum(sum(r["steps"]) for r in inst_rows if r["level"] > 8) if (include_ez_warm and at == "ez") else 0
            by_lvl = {r["level"]: r for r in inst_rows if (lmax is None or r["level"] <= lmax)}
            first_lvl = True
            for lvl in sorted(by_lvl) if not censor else range(9):
                r = by_lvl.get(lvl)
                if r is None:
                    if censor:
                        break
                    continue
                steps = list(r["steps"])
                outs = list(r["outs"])
                if clamp_human_zero and at == "human":
                    steps = [max(1, s) for s in steps]
                if drop_zero_step_wins and at == "human":
                    # treat 0-step wins as non-wins or drop episode? check dropping 0-step wins
                    pairs = [(s, o) for s, o in zip(steps, outs) if not (s == 0 and o == "win")]
                    steps = [p[0] for p in pairs]
                    outs = [p[1] for p in pairs]
                d = compute_disc(steps, outs)
                if d is not None:
                    if first_lvl and include_ez_warm and at == "ez":
                        d += warm
                    samples[model].append(d)
                    if at == "human":
                        human_by_subj[iid].append(d)
                first_lvl = False
                if censor and not has_consec_wins(outs, 2):
                    break
        return samples, human_by_subj

    human_configs = [
        ("PC_rebuilt_all12", dict(lmax=8, censor=True, drop_sub01=False, clamp_human_zero=False, drop_zero_step_wins=False, games_filter=None)),
        ("PC_clamp0to1", dict(lmax=8, censor=True, drop_sub01=False, clamp_human_zero=True, drop_zero_step_wins=False, games_filter=None)),
        ("PC_drop_zero_wins", dict(lmax=8, censor=True, drop_sub01=False, clamp_human_zero=False, drop_zero_step_wins=True, games_filter=None)),
        ("PC_drop_sub01", dict(lmax=8, censor=True, drop_sub01=True, clamp_human_zero=False, drop_zero_step_wins=False, games_filter=None)),
        ("PC_4games_B1", dict(lmax=8, censor=True, drop_sub01=False, clamp_human_zero=False, drop_zero_step_wins=False, games_filter=GAMES_4)),
        ("PC_human_incl_9_11", dict(lmax=None, censor=True, drop_sub01=False, clamp_human_zero=False, drop_zero_step_wins=False, games_filter=None)),
    ]

    sens_rows = []
    for cname, kw in human_configs:
        if cname == "PC_human_incl_9_11":
            # allow human levels >8 uncensored or censored? check uncensored human >8 vs 0..8
            samp, h_by_s = get_disc_samples(reb, lmax=8, censor=True)
            # add human >8 wins to human
            for r in reb:
                if r["agent_type"] == "human" and r["level"] > 8:
                    d = compute_disc(r["steps"], r["outs"])
                    if d is not None:
                        samp["Human"].append(d)
        else:
            samp, h_by_s = get_disc_samples(reb, **kw)
        h_log = np.log1p(samp["Human"])
        # Subject-equal-weighted human (1000 resamples or exact subject-mean weights)
        subj_weights = []
        h_vals_w = []
        for s_id, vals in h_by_s.items():
            for v in vals:
                h_vals_w.append(np.log1p(v))
                subj_weights.append(1.0 / len(vals))
        print(f"\n-- {cname}: Human n_disc={len(h_log)}, med={np.median(samp['Human']):.1f} --")
        for m in ["DDQN", "EfficientZero", "EMPA", "deepseek/deepseek-v4-pro", "deepseek/deepseek-v4-flash", "deepseek/deepseek-v3.2", "qwen/qwen3.5-9b", "qwen/qwen3.5-27b", "qwen/qwen3.5-35b-a3b", "qwen/qwen3.5-122b-a10b", "qwen/qwen3.5-397b-a17b"]:
            if m not in samp or not samp[m]:
                continue
            a_log = np.log1p(samp[m])
            emd_pool = float(wasserstein_distance(h_log, a_log))
            emd_subj_eq = float(wasserstein_distance(h_vals_w, a_log, u_weights=subj_weights))
            print(f"  {m:28s}: n={len(a_log):3d}, EMD_pooled={emd_pool:.3f}, EMD_subj_eq_wt={emd_subj_eq:.3f}")
            sens_rows.append({
                "config": cname, "model": m, "n_human": len(h_log), "n_agent": len(a_log),
                "emd_pooled": round(emd_pool, 4), "emd_subj_eq_wt": round(emd_subj_eq, 4),
            })

    with (OUT_DIR / "human_sensitivity_emds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)

    # 3. Quantify sub-01's share of 1-step / 0-step execution wins in Human execution distribution
    print("\n=== 3. HUMAN 0-KEYPRESS EPISODES IN EXECUTION & DISCOVERY (REBUILT vs RELEASED) ===")
    h_reb = [r for r in reb if r["agent_type"] == "human" and r["level"] <= 8]
    exec_zero_by_subj = Counter()
    exec_all_by_subj = Counter()
    exec_zero_total = 0
    exec_total = 0
    for r in h_reb:
        ex = compute_exec(r["steps"], r["outs"], False)
        exec_total += len(ex)
        exec_all_by_subj[r["instance_id"]] += len(ex)
        z = sum(1 for s in ex if s == 0)
        exec_zero_total += z
        if z:
            exec_zero_by_subj[r["instance_id"]] += z
    print(f"Total human execution wins (lvl<=8): {exec_total}, with 0 keypresses: {exec_zero_total} ({100*exec_zero_total/exec_total:.1f}%)")
    print(f"Top subjects with 0-step execution wins: {exec_zero_by_subj.most_common(10)}")
    # Human execution median without 0-step wins / without sub-01
    ex_no_zero = [s for r in h_reb for s in compute_exec(r["steps"], r["outs"], False) if s > 0]
    ex_no_sub01 = [s for r in h_reb if r["instance_id"] != "sub-01" for s in compute_exec(r["steps"], r["outs"], False)]
    print(f"Human exec median: all={np.median([s for r in h_reb for s in compute_exec(r['steps'], r['outs'], False)]):.1f}, drop_0step={np.median(ex_no_zero):.1f}, drop_sub01={np.median(ex_no_sub01):.1f}")

    # Also check how many subjects contribute to human discovery (711) and execution (2311)
    h_inv = list(csv.DictReader(HUMAN_INV_CSV.open("r", encoding="utf-8")))
    h_inv_08 = [r for r in h_inv if int(r["level"]) <= 8]
    by_s_solved = Counter()
    by_s_disc_cens = Counter()
    for r in h_inv_08:
        if int(r["any_win"]):
            by_s_solved[r["subject"]] += 1
    samp_pc, h_by_s_pc = get_disc_samples(reb, lmax=8, censor=True)
    counts_disc = [len(h_by_s_pc[f"sub-{i:02d}"]) for i in range(1, 33)]
    counts_exec = [exec_all_by_subj[f"sub-{i:02d}"] for i in range(1, 33)]
    print(f"Discovery obs per subject (n=32): min={min(counts_disc)}, med={np.median(counts_disc):.1f}, max={max(counts_disc)}, sum={sum(counts_disc)}")
    print(f"Execution wins per subject (n=32): min={min(counts_exec)}, med={np.median(counts_exec):.1f}, max={max(counts_exec)}, sum={sum(counts_exec)}")


if __name__ == "__main__":
    main()
