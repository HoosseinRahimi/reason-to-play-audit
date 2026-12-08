#!/usr/bin/env python3
"""Shared library for reruns/stats: slot table, weighted metrics, KM imputation.

Re-implements (self-contained, no upstream import) the blocked-curriculum slot logic of
audit2/behavior-stats/inv5_survival_censoring.py::build_detailed_survival, which itself follows
upstream analysis/behavioral/plots.py::derive_survival (censor_after_failure=True, 2 consecutive wins).

Slot = (agent run/participant-game, level 0..8).  Slot status:
  solved        : first win observed (pc_observed=1)                          -> discovery time = steps (or frames) up to first win
  unsolved      : level was played (row present), no win, not blocked          -> censored at steps played on that level
  blocked       : level row present but an earlier level was not mastered (>=2 consecutive wins)  [curriculum-censored]
  absent        : no episode row for the level                                 -> censored at the run's realised total
  never_reached = blocked U absent
Times are available on two clocks:
  native : steps as in the released table (human = non-idle keypress frames; LRM = decisions; DDQN/EZ/EMPA = env steps)
  frames : engine frames (human/LRM = sum of episode_frames, LRM ~4 frames/decision; DDQN/EZ/EMPA frames == steps)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

EPISODES_CSV = Path.home() / "work/rtp-repro/run/out/episodes_rebuilt_ez_warmup.csv"

LRM_MODELS = [
    "deepseek/deepseek-v3.2", "deepseek/deepseek-v4-pro", "deepseek/deepseek-v4-flash",
    "qwen/qwen3.5-9b", "qwen/qwen3.5-27b", "qwen/qwen3.5-35b-a3b",
    "qwen/qwen3.5-122b-a10b", "qwen/qwen3.5-397b-a17b",
]
LRM_SHORT = {
    "deepseek/deepseek-v3.2": "DeepSeek-V3.2", "deepseek/deepseek-v4-flash": "DeepSeek V4-Flash",
    "deepseek/deepseek-v4-pro": "DeepSeek V4-Pro", "qwen/qwen3.5-9b": "Qwen3.5-9B",
    "qwen/qwen3.5-27b": "Qwen3.5-27B", "qwen/qwen3.5-35b-a3b": "Qwen3.5-35B",
    "qwen/qwen3.5-122b-a10b": "Qwen3.5-122B", "qwen/qwen3.5-397b-a17b": "Qwen3.5-397B",
}
LRM_LABELS = [LRM_SHORT[m] for m in LRM_MODELS]
REFS = ["DDQN", "EfficientZero (+warmup)", "EMPA"]
REF_SHORT = {"DDQN": "DDQN", "EfficientZero (+warmup)": "EZ+warmup", "EMPA": "EMPA"}
AGENT_LABELS = ["Human"] + REFS + LRM_LABELS   # order used everywhere
LLM_VARIANT = ("copied-reasoning", "elaborate")
HS = (300, 1125, 1600, 4500)
CLOCKS = ("native", "frames")


def label_of(model: str) -> str | None:
    if model == "Human":
        return "Human"
    if model == "DDQN":
        return "DDQN"
    if model == "EfficientZero":
        return "EfficientZero (+warmup)"
    if model == "EMPA":
        return "EMPA"
    return LRM_SHORT.get(model)


def load_episodes(path: Path = EPISODES_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ("episode_steps", "episode_frames", "episode_outcomes"):
        df[c] = df[c].apply(json.loads)
    return df


def has_consecutive_wins(outs, n=2) -> bool:
    s = 0
    for o in outs:
        if o == "win":
            s += 1
            if s >= n:
                return True
        else:
            s = 0
    return False


def first_win(steps, outs):
    cum = 0
    for s, o in zip(steps, outs):
        if o == "win":
            return cum + s
        cum += s
    return None


def build_slots(df: pd.DataFrame) -> pd.DataFrame:
    """Slot-level table for Human, DDQN, EZ(+warmup), EMPA and the 8 LRMs (copied-reasoning/elaborate)."""
    rows = []
    keys = ["agent_type", "model", "rationale_mode", "suggestion_level", "instance_id", "game", "cohort"]
    for k, g in df.groupby(keys, sort=True):
        agent_type, model, rm, sl, inst, game, cohort = k
        if agent_type == "llm" and (rm, sl) != LLM_VARIANT:
            continue
        label = label_of(model)
        if label is None:
            continue
        warm = 0
        if agent_type == "ez":
            warm = int(sum(sum(s) for s in g.loc[g.level > 8, "episode_steps"]))
        gl = g[g.level <= 8].sort_values("level")
        by_level = {int(r.level): r for r in gl.itertuples()}
        first_lvl = int(gl.iloc[0].level) if len(gl) else None

        def frames_of(r):
            fr = r.episode_frames
            if any(x is None for x in fr):
                return list(r.episode_steps)   # baselines: frames == steps
            return list(fr)

        tot_nat = sum(sum(r.episode_steps) for r in by_level.values()) + warm
        tot_fr = sum(sum(frames_of(r)) for r in by_level.values()) + warm
        inst_cens_nat, inst_cens_fr = max(tot_nat, 1), max(tot_fr, 1)

        first_fail = None
        for lvl in range(9):
            censored_after_fail = first_fail is not None and lvl > first_fail
            r = by_level.get(lvl)
            base = dict(label=label, agent_type=agent_type, instance_id=inst, game=game, cohort=cohort, level=lvl)
            if r is None:
                rows.append({**base, "status": "absent", "pc_observed": 0,
                             "disc_nat": np.nan, "disc_fr": np.nan,
                             "cens_nat": float(inst_cens_nat), "cens_fr": float(inst_cens_fr), "raw_won": 0})
                if first_fail is None:
                    first_fail = lvl
                continue
            st, fr, outs = r.episode_steps, frames_of(r), r.episode_outcomes
            # discovery (steps and frames) = cumulative up to and including first win
            dn = df_ = None
            cn = cf = 0
            for s, f, o in zip(st, fr, outs):
                if o == "win":
                    dn, df_ = cn + s, cf + f
                    break
                cn += s
                cf += f
            lvl_tot_nat, lvl_tot_fr = float(sum(st)), float(sum(fr))
            if lvl == first_lvl and warm > 0:
                lvl_tot_nat += warm
                lvl_tot_fr += warm
                if dn is not None:
                    dn += warm
                    df_ += warm
            raw_won = int(dn is not None)
            pc_obs = int(dn is not None and not censored_after_fail)
            if pc_obs:
                status = "solved"
                cens_nat, cens_fr = float(dn), float(df_)
            elif censored_after_fail:
                status = "blocked"
                cens_nat, cens_fr = float(inst_cens_nat), float(inst_cens_fr)
            else:
                status = "unsolved"
                cens_nat, cens_fr = lvl_tot_nat, lvl_tot_fr
            rows.append({**base, "status": status, "pc_observed": pc_obs,
                         "disc_nat": float(dn) if pc_obs else np.nan,
                         "disc_fr": float(df_) if pc_obs else np.nan,
                         "cens_nat": max(cens_nat, 1.0), "cens_fr": max(cens_fr, 1.0), "raw_won": raw_won})
            if not has_consecutive_wins(outs, 2) and first_fail is None:
                first_fail = lvl
    s = pd.DataFrame(rows)
    s["never_reached"] = s.status.isin(["blocked", "absent"]).astype(int)
    s["gc"] = s.game + "|" + s.cohort
    # bootstrap/cluster unit for agents (as inv5 design A)
    def unit(r):
        if r.label == "Human":
            return r.instance_id
        if r.label == "DDQN":
            return r.instance_id
        if r.label == "EMPA":
            return r.game + "|" + r.cohort + "|" + r.instance_id
        return r.game + "|" + r.cohort
    s["unit"] = [unit(r) for r in s.itertuples()]
    s["run"] = s.label + "#" + s.game + "|" + s.cohort + "|" + s.instance_id  # run identity (for within-gc resampling)
    return s


# ----------------------------------------------------------------------------------------------
# weighted primitives (frequency weights; weights may be 0)
# ----------------------------------------------------------------------------------------------
def wasserstein_w(u, uw, v, vw) -> float:
    """1-D Wasserstein-1 between weighted empirical distributions (frequency weights)."""
    uw = np.asarray(uw, float)
    vw = np.asarray(vw, float)
    su, sv = uw.sum(), vw.sum()
    if su <= 0 or sv <= 0:
        return np.nan
    allv = np.concatenate([u, v])
    order = np.argsort(allv, kind="mergesort")
    xs = allv[order]
    cu = np.concatenate([uw, np.zeros(len(v))])[order].cumsum() / su
    cv = np.concatenate([np.zeros(len(u)), vw])[order].cumsum() / sv
    return float(np.sum(np.abs(cu[:-1] - cv[:-1]) * np.diff(xs)))


def km_weighted(times, observed, w):
    """Weighted Kaplan-Meier (events at a tie occur before censoring, at-risk = weight with t >= t_i).
    Returns (event_times incl. leading 0, survival after each event incl. leading 1)."""
    keep = w > 0
    t, o, ww = times[keep], observed[keep], w[keep]
    if len(t) == 0:
        return np.array([0.0]), np.array([1.0])
    order = np.argsort(t, kind="mergesort")
    t, o, ww = t[order], o[order], ww[order]
    ut, first = np.unique(t, return_index=True)
    # weight at each unique time, split into event weight and total weight
    tot = np.add.reduceat(ww, first)
    ev = np.add.reduceat(ww * o, first)
    at_risk = tot[::-1].cumsum()[::-1]
    mask = ev > 0
    ev_t = ut[mask]
    surv = np.cumprod(1.0 - ev[mask] / at_risk[mask])
    return np.concatenate([[0.0], ev_t]), np.concatenate([[1.0], surv])


def km_impute_log1p_w(times, observed, w, H):
    """For censored slots: E[log1p(min(T,H)) | T>c] under the (weighted) KM curve built from (times, observed).
    Observed slots: log1p(min(t,H)).  Equivalent to inv5.km_impute_log1p (checked in 01_point_estimates.py).
    Vectorised via the cumulative integral G(u)=int_0^u S(exp(v)-1) dv."""
    st, ss = km_weighted(times, observed, w)
    uk = np.log1p(st)
    seg = ss[:-1] * np.diff(uk)
    G = np.concatenate([[0.0], np.cumsum(seg)])           # G at knots
    ucap = np.log1p(H)
    out = np.log1p(np.minimum(times, H)).astype(float)
    cens = observed == 0
    if cens.any():
        c = times[cens]
        idx = np.searchsorted(st, c, side="right") - 1
        s_c = ss[idx]
        u_start = np.log1p(c)
        Gs = G[idx] + ss[idx] * (u_start - uk[idx])
        kcap = np.searchsorted(st, H, side="left") - 1     # last knot with t < H  (events at exactly H excluded, as inv5)
        kcap = max(kcap, 0)
        Gcap = G[kcap] + ss[kcap] * (ucap - uk[kcap])
        val = np.where(c >= H, ucap,
                       np.where(s_c <= 1e-12, np.log1p(np.minimum(c, H)), u_start + (Gcap - Gs) / np.where(s_c > 1e-12, s_c, 1.0)))
        out[cens] = val
    return out


class AgentData:
    """Per-agent slot arrays for fast per-draw evaluation (weights vary, values fixed)."""

    def __init__(self, sl: pd.DataFrame):
        self.n = len(sl)
        self.status = sl.status.values
        self.solved = (sl.pc_observed.values == 1)
        self.reached = (sl.never_reached.values == 0)
        self.t = {"native": sl.disc_nat.values, "frames": sl.disc_fr.values}
        self.c = {"native": sl.cens_nat.values, "frames": sl.cens_fr.values}
        self.level = sl.level.values

    def capped(self, clock: str, H: float):
        d = self.t[clock]
        return np.where(self.solved, np.minimum(np.where(self.solved, d, 0.0), H), float(H))


def human_cache(ad_h: AgentData, wh, hs=HS, clocks=CLOCKS) -> dict:
    """Per-draw human-side quantities shared by all agent comparisons."""
    hc = {}
    for clock in clocks:
        for H in hs:
            ch = ad_h.capped(clock, H)
            lh = np.log1p(ch)
            ph = float(np.sum(wh * (ad_h.solved & (np.where(ad_h.solved, ad_h.t[clock], np.inf) <= H))) / wh.sum())
            mh = float(np.sum(wh * lh) / wh.sum())
            ih = km_impute_log1p_w(_times(ad_h, clock), ad_h.solved.astype(int), wh, H)
            hc[(clock, H)] = (lh, ph, mh, ih)
    return hc


def point_metrics(ad_a: AgentData, wa, ad_h: AgentData, wh, hs=HS, clocks=CLOCKS, hc=None) -> dict:
    """All metrics of agent a vs human h under weights wa, wh. Returns flat dict."""
    out = {}
    if wa.sum() <= 0 or wh.sum() <= 0:
        return {k: np.nan for k in metric_names(hs, clocks, extra=True)}
    if hc is None:
        hc = human_cache(ad_h, wh, hs, clocks)
    # paper metric: solved-only log1p EMD on native clock; plus the same on frames clock
    for clock in clocks:
        sa, sh = ad_a.solved, ad_h.solved
        key = "EMD_PC" if clock == "native" else "EMD_PC_frames"
        out[key] = wasserstein_w(np.log1p(ad_h.t[clock][sh]), wh[sh], np.log1p(ad_a.t[clock][sa]), wa[sa])
    for clock in clocks:
        sfx = "" if clock == "native" else "_frames"
        for H in hs:
            lh, ph, mh, ih = hc[(clock, H)]
            la = np.log1p(ad_a.capped(clock, H))
            out[f"EMD_cap_{H}{sfx}"] = wasserstein_w(lh, wh, la, wa)
            ra, rh = ad_a.reached, ad_h.reached
            out[f"EMD_capexcl_{H}{sfx}"] = wasserstein_w(lh[rh], wh[rh], la[ra], wa[ra])
            # sub-distribution KM identities: P(win<=H) = weighted share of solved slots with t<=H ; RMST_log1p(H)=mean(log1p(capped))
            pa = float(np.sum(wa * (ad_a.solved & (np.where(ad_a.solved, ad_a.t[clock], np.inf) <= H))) / wa.sum())
            out[f"P_{H}{sfx}"] = pa
            out[f"Pdiff_{H}{sfx}"] = abs(pa - ph)
            ma = float(np.sum(wa * la) / wa.sum())
            out[f"RMST_{H}{sfx}"] = ma
            out[f"RMSTdiff_{H}{sfx}"] = abs(ma - mh)
            out[f"P_H_human_{H}{sfx}"] = ph
            out[f"RMST_H_human_{H}{sfx}"] = mh
            # KM-imputed EMD (true KM with run/level censor times)
            ia = km_impute_log1p_w(_times(ad_a, clock), ad_a.solved.astype(int), wa, H)
            out[f"EMD_KM_{H}{sfx}"] = wasserstein_w(ih, wh, ia, wa)
    return out


def _times(ad: AgentData, clock: str):
    """KM time vector: discovery time if solved else censoring time."""
    return np.where(ad.solved, np.where(ad.solved, ad.t[clock], 0.0), ad.c[clock])


METRIC_FAMILIES = {
    # name template -> (direction label) all are 'closer to human = smaller'
}


def metric_names(hs=HS, clocks=CLOCKS, extra=False):
    """Names of the keys returned by point_metrics (extra=True adds the human-side helper columns)."""
    names = ["EMD_PC"] + (["EMD_PC_frames"] if "frames" in clocks else [])
    for clock in clocks:
        sfx = "" if clock == "native" else "_frames"
        for H in hs:
            names += [f"EMD_cap_{H}{sfx}", f"EMD_capexcl_{H}{sfx}", f"P_{H}{sfx}", f"Pdiff_{H}{sfx}", f"RMST_{H}{sfx}",
                      f"RMSTdiff_{H}{sfx}", f"P_H_human_{H}{sfx}", f"RMST_H_human_{H}{sfx}", f"EMD_KM_{H}{sfx}"]
    return names
