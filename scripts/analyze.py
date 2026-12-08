"""Stage-B analysis. Works on any episode table (rebuilt or released).

usage: analyze.py TABLE.csv OUTDIR [--ez-warmup-csv ez_with_warmup.csv] [--boot 2000] [--label NAME]

Uses the release's own functions (analysis.behavioral.plots: derive_survival, compute_execution,
_select_agent, LLM_VARIANT) so that "PC" (primary condition) = release defaults:
  forced-blocked-curricula ON, 2 consecutive wins, LRM = copied-reasoning/elaborate,
  EMD = scipy wasserstein_distance on log1p(discovery steps), pooled over all game-cohort-levels.
Everything else is labelled a variant.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance as W1
from analysis.behavioral import plots as P

ap = argparse.ArgumentParser()
ap.add_argument("table"); ap.add_argument("out")
ap.add_argument("--ez-warmup-csv"); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--label", default="table"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

raw = P.load_data(Path(a.table))
if a.ez_warmup_csv:   # replace EZ rows by the patched (levels 0-12) rows
    ez = P.load_data(Path(a.ez_warmup_csv))
    raw = pd.concat([raw[raw.agent_type != "ez"], ez], ignore_index=True)
LLMS = P.ALL_LLM_MODELS
AGENTS = ["DDQN", "EfficientZero", "EMPA"] + LLMS
SHORT = {**P.LLM_SHORT}
def is_llm(m): return m in LLMS
def sel(df, m):
    return P._select_agent(df, m, "llm" if is_llm(m) else None)
ID = ["game", "cohort", "level"]
def lab(m): return SHORT.get(m, m)

def surv_of(df, **kw): return P.derive_survival(df, **kw)
def disc(sv, m):
    s = sel(sv[sv.observed == 1], m); return s
tf = {"log1p": np.log1p, "ln": lambda x: np.log(np.maximum(x, 1)), "log10": lambda x: np.log10(np.maximum(x, 1)), "raw": lambda x: x}
def emd(h, v, t="log1p"):
    h = np.asarray(h, float); v = np.asarray(v, float)
    if len(h) < 2 or len(v) < 2: return np.nan
    return W1(tf[t](h), tf[t](v))

# ---------- survival tables ----------
surv = {}
for name, kw in {"PC": dict(), "PC_nowarm": dict(), "PC_warm": dict(include_ez_curriculum=True),
                 "noCens": dict(censor_after_failure=False), "noCens_warm": dict(censor_after_failure=False, include_ez_curriculum=True)}.items():
    surv[name] = surv_of(raw, **kw)
    surv[name].to_csv(OUT / f"surv_{name}.csv", index=False)
has_warm = (raw[(raw.agent_type == "ez")].level > 8).any()
print("EZ warmup rows (level>8) present in table:", bool(has_warm))
PRIMARY = "PC_warm"   # EZ counted with warmup as in the paper's 3.22; other agents unaffected
sv = surv[PRIMARY]

# ---------- I1-I5 integrity / solve rates ----------
rows = []
r8 = raw[raw.level <= 8]
def solved_rows(df):
    return df[df.episode_outcomes.apply(lambda o: "win" in o)]
for m in ["Human"] + AGENTS:
    d = sel(r8, m) if m != "Human" else r8[r8.model == "Human"]
    n_inst = d.groupby(["instance_id", "game", "cohort"]).ngroups
    reached = len(d[d.episode_steps.apply(len) > 0])
    solved = len(solved_rows(d))
    slots = n_inst * 9
    rows.append(dict(agent=lab(m), n_instances=n_inst, game_cohorts=d.groupby(["game", "cohort"]).ngroups,
                     subjects=d.instance_id.nunique() if m == "Human" else np.nan,
                     reached_rows=reached, solved_levels=solved, available_denominator=slots,
                     solve_rate_available=solved / slots if slots else np.nan,
                     solve_rate_reached=solved / reached if reached else np.nan,
                     solved_after_blocked_censoring=int(sel(sv, m)["observed"].sum()) if m != "Human" else int(sv[sv.model == "Human"].observed.sum())))
pd.DataFrame(rows).to_csv(OUT / "solve_rates.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())

# ---------- units: frames per step ----------
fr = []
for m in ["Human"] + LLMS:
    d = (raw[(raw.model == "Human")] if m == "Human" else sel(raw, m))
    d = d[d.level <= 8]
    ratios = []
    for _, r in d.iterrows():
        fs = r.get("episode_frames"); 
        if isinstance(fs, str): fs = json.loads(fs)
        if not isinstance(fs, list): continue
        for f, s in zip(fs, r.episode_steps):
            if s > 0 and f is not None: ratios.append(f / s)
    if ratios:
        fr.append(dict(agent=lab(m), n_episodes=len(ratios), median_frames_per_step=np.median(ratios),
                       q1=np.percentile(ratios, 25), q3=np.percentile(ratios, 75), mean=np.mean(ratios)))
pd.DataFrame(fr).to_csv(OUT / "frames_per_step.csv", index=False)
print(pd.DataFrame(fr).round(3).to_string())

# ---------- execution ----------
def exec_steps(df, truncate_two_wins=False):
    out = []
    for _, r in df[df["level"] <= 8].iterrows():
        st, oc = list(r.episode_steps), list(r.episode_outcomes)
        if truncate_two_wins:
            streak = 0
            for i, o in enumerate(oc):
                streak = streak + 1 if o == "win" else 0
                if streak >= 2: st, oc = st[:i + 1], oc[:i + 1]; break
        out += P.compute_execution(st, oc)
    return np.array(out, float)
EX = {}
for m in ["Human"] + AGENTS:
    d = raw[raw.model == "Human"] if m == "Human" else sel(raw, m)
    EX[m] = exec_steps(d)
EXH2 = exec_steps(raw[raw.model == "Human"], True)
ex_rows = []
for m in ["Human"] + AGENTS:
    e = EX[m]
    r = dict(agent=lab(m), n=len(e), median=np.median(e) if len(e) else np.nan,
             q1=np.percentile(e, 25) if len(e) else np.nan, q3=np.percentile(e, 75) if len(e) else np.nan)
    if m != "Human" and len(e) >= 2:
        r["exec_emd_log1p"] = emd(EX["Human"], e)
        r["exec_emd_vs_human_truncated2wins"] = emd(EXH2, e)
    ex_rows.append(r)
ex_rows.append(dict(agent="Human (truncated after 2 consecutive wins; paper 2.4 wording)", n=len(EXH2), median=np.median(EXH2),
                    q1=np.percentile(EXH2, 25), q3=np.percentile(EXH2, 75)))
pd.DataFrame(ex_rows).to_csv(OUT / "execution.csv", index=False)
print(pd.DataFrame(ex_rows).round(3).to_string())

# ---------- discovery EMD: point estimates, variants ----------
def human_vals(s): return s[s.model == "Human"]["discovery_steps"].dropna().astype(float).values
def agent_vals(s, m): return sel(s[s.observed == 1], m)["discovery_steps"].astype(float).values
res = []
for m in AGENTS:
    r = dict(agent=lab(m))
    hv = human_vals(surv["PC"][surv["PC"].observed == 1]) if True else None
    for name in ["PC_nowarm", "PC_warm"]:
        s = surv[name]; s1 = s[s.observed == 1]
        r[f"EMD_{name}"] = emd(human_vals(s1), agent_vals(s, m))
    s = surv["PC_warm"]; s1 = s[s.observed == 1]
    H, V = human_vals(s1), agent_vals(s, m)
    r["n_agent"] = len(V); r["n_human"] = len(H)
    r["EMD_PC_ln"] = emd(H, V, "ln"); r["EMD_PC_log10"] = emd(H, V, "log10"); r["EMD_PC_raw_steps"] = emd(H, V, "raw")
    sn = surv["noCens_warm"]; sn1 = sn[sn.observed == 1]
    r["EMD_noCens"] = emd(human_vals(sn1), agent_vals(sn, m))
    # S4 per game-cohort macro
    ems = []
    for (g, c), ha in s1[s1.model == "Human"].groupby(["game", "cohort"]):
        va = sel(s1, m); va = va[(va.game == g) & (va.cohort == c)]["discovery_steps"].astype(float).values
        e = emd(ha["discovery_steps"].astype(float).values, va)
        if not np.isnan(e): ems.append(e)
    r["EMD_macro_per_game_cohort"] = np.mean(ems) if ems else np.nan; r["n_game_cohorts_macro"] = len(ems)
    # S5 common coverage: human restricted to the (game,cohort,level) cells the agent observed
    sa = sel(s1, m); cells = set(map(tuple, sa[ID].values))
    hh = s1[s1.model == "Human"]; hh = hh[[tuple(x) in cells for x in hh[ID].values]]
    r["EMD_common_cells"] = emd(hh["discovery_steps"].astype(float).values, V); r["n_cells"] = len(cells); r["n_human_in_cells"] = len(hh)
    res.append(r)
res = pd.DataFrame(res)

# S3: step-unit normalisation, via episode_frames where available (human, LRM)
def with_frames(df, human_div=1.0):
    d = df.copy()
    def conv(r):
        fs = r.episode_frames
        if isinstance(fs, str): fs = json.loads(fs)
        if r.agent_type in ("human", "llm") and isinstance(fs, list) and len(fs) == len(r.episode_steps):
            return [f / (human_div if r.agent_type == "human" else 1.0) for f in fs]
        return r.episode_steps
    d["episode_steps"] = d.apply(conv, axis=1); return d
if "episode_frames" in raw.columns and raw.episode_frames.notna().any():
    for lbl, hd in [("S3a_human_frames/4_vs_LRM_decisions", 4.0), ("S3b_human_frames_vs_LRM_frames", 1.0)]:
        if lbl.startswith("S3a"):
            d = raw.copy()   # human frames/4, LRM left in decisions
            def conv(r):
                fs = r.episode_frames
                if isinstance(fs, str): fs = json.loads(fs)
                if r.agent_type == "human" and isinstance(fs, list): return [f / 4.0 for f in fs]
                return r.episode_steps
            d["episode_steps"] = d.apply(conv, axis=1)
        else:
            d = with_frames(raw, 1.0)
        sx = surv_of(d, include_ez_curriculum=True); sx1 = sx[sx.observed == 1]
        res[f"EMD_{lbl}"] = [emd(human_vals(sx1), agent_vals(sx, m)) for m in AGENTS]
res.to_csv(OUT / "discovery_emd.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(res.round(3).to_string())

# ---------- bootstrap ----------
rng = np.random.default_rng(a.seed)
s = surv["PC_warm"]; s1 = s[s.observed == 1]
def unit_arrays(m):
    d = s1[s1.model == "Human"] if m == "Human" else sel(s1, m)
    if m == "Human": key = d.instance_id          # subject
    elif m == "DDQN": key = d.instance_id                    # run
    elif m == "EMPA": key = d.game + "|" + d.cohort + "|" + d.instance_id.astype(str)  # (game, cohort, trial) instance; 18 clusters
    # NOTE (2026-12-08): EMPA was previously keyed by instance_id alone (3 trial labels -> 3 clusters), which made its CI too narrow.
    else: key = d.game + "|" + d.cohort                      # LRM, EZ: game-cohort
    d = d.assign(_u=key.values)
    units = {u: np.log1p(g.discovery_steps.astype(float).values) for u, g in d.groupby("_u")}
    return units
# unit universe: resample over all units the agent *has*, but for LRM/EZ include unit with no solved levels as empty
def all_units(m):
    d = raw[raw.model == "Human"] if m == "Human" else sel(raw, m)
    d = d[d.level <= 8]
    if m == "Human" or m == "DDQN": return sorted(d.instance_id.unique())
    if m == "EMPA": return sorted((d.game + "|" + d.cohort + "|" + d.instance_id.astype(str)).unique())
    return sorted((d.game + "|" + d.cohort).unique())
U = {m: unit_arrays(m) for m in ["Human"] + AGENTS}
UU = {m: all_units(m) for m in ["Human"] + AGENTS}
def draw(m):
    idx = rng.integers(0, len(UU[m]), len(UU[m]))
    parts = [U[m].get(UU[m][i], np.empty(0)) for i in idx]
    return np.concatenate(parts) if parts else np.empty(0)
B = a.boot
boot = {m: np.full(B, np.nan) for m in AGENTS}
for b in range(B):
    h = draw("Human")
    for m in AGENTS:
        v = draw(m)
        if len(v) >= 2 and len(h) >= 2: boot[m][b] = W1(h, v)
bres = []
def ci(x): x = x[~np.isnan(x)]; return (np.percentile(x, 2.5), np.percentile(x, 97.5), len(x)) if len(x) else (np.nan,) * 3
pt = {lab(r.agent): r.EMD_PC_warm for r in res.itertuples()} if False else {r["agent"]: r["EMD_PC_warm"] for _, r in res.iterrows()}
for m in AGENTS:
    lo, hi, n = ci(boot[m]); bres.append(dict(agent=lab(m), EMD=pt[lab(m)], ci_lo=lo, ci_hi=hi, valid_resamples=n))
pd.DataFrame(bres).to_csv(OUT / "bootstrap_emd.csv", index=False)
print(pd.DataFrame(bres).round(3).to_string())
dres = []
for ref in ["DDQN", "EfficientZero", "EMPA"]:
    for m in LLMS:
        d = boot[m] - boot[ref]; d = d[~np.isnan(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        dres.append(dict(llm=lab(m), reference=ref, diff_point=pt[lab(m)] - pt[ref], ci_lo=lo, ci_hi=hi,
                         excludes_0=(lo > 0) or (hi < 0), p_llm_better=float((d < 0).mean())))
pd.DataFrame(dres).to_csv(OUT / "bootstrap_diff.csv", index=False)
print(pd.DataFrame(dres).round(3).to_string())
# rank of V4-Pro
print("V4-Pro rank under PC:", sorted(LLMS, key=lambda m: pt[lab(m)]).index("deepseek/deepseek-v4-pro") + 1, "of 8")
