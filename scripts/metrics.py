"""Compute per-agent solve rate, discovery EMD vs humans, execution medians from an
episode table, using the release's own functions (analysis.behavioral.plots).

usage: metrics.py EPISODES.csv OUT_PREFIX [--no-forced-blocked] [--ez-curriculum]
Writes OUT_PREFIX_metrics.csv and OUT_PREFIX_surv.csv
"""
import argparse, json, sys
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from analysis.behavioral import plots as P

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("out")
ap.add_argument("--no-forced-blocked", action="store_true")
ap.add_argument("--ez-curriculum", action="store_true")
a = ap.parse_args()

raw = P.load_data(__import__("pathlib").Path(a.csv))
surv = P.derive_survival(raw, censor_after_failure=not a.no_forced_blocked,
                         include_ez_curriculum=a.ez_curriculum)
surv.to_csv(a.out + "_surv.csv", index=False)

def select(df, model):
    return P._select_agent(df, model, "llm" if model.startswith(("deepseek", "qwen")) else None)

agents = ["Human", "DDQN", "EfficientZero", "EMPA"] + P.ALL_LLM_MODELS
# reached = level has >=1 episode row in raw table
raw8 = raw[raw["level"] <= 8].copy()
raw8["has_ep"] = raw8["episode_steps"].apply(len) > 0
reached_keys = raw8[raw8.has_ep].apply(lambda r: (r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"], r["level"]), axis=1)
reached = set(reached_keys)
surv["reached"] = surv.apply(lambda r: (r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"], r["level"]) in reached, axis=1)

def exec_steps(df):
    out = []
    for _, r in df[df["level"] <= 8].iterrows():
        out += P.compute_execution(r["episode_steps"], r["episode_outcomes"])
    return np.array(out, float)

hum = select(surv[surv.observed == 1], "Human")["discovery_steps"].astype(float).values
rows = []
for m in agents:
    s = select(surv, m)
    r = select(raw, m)
    d = s[s.observed == 1]["discovery_steps"].astype(float).values
    ex = exec_steps(r)
    row = dict(agent=m, n_instances=s.groupby(["instance_id", "game", "cohort"]).ngroups,
               slots=len(s), solved=int(s.observed.sum()),
               solve_rate_avail=s.observed.sum() / max(len(s), 1),
               reached=int(s.reached.sum()),
               solve_rate_reached=s[s.reached].observed.sum() / max(s.reached.sum(), 1),
               n_disc=len(d), disc_median=np.median(d) if len(d) else np.nan)
    if len(d) >= 2 and m != "Human":
        row["emd_log1p"] = wasserstein_distance(np.log1p(hum), np.log1p(d))
        row["emd_ln"] = wasserstein_distance(np.log(np.maximum(hum, 1)), np.log(np.maximum(d, 1)))
        row["emd_log10"] = wasserstein_distance(np.log10(np.maximum(hum, 1)), np.log10(np.maximum(d, 1)))
        row["emd_raw"] = wasserstein_distance(hum, d)
    row["n_exec"] = len(ex)
    if len(ex):
        row["exec_median"], row["exec_q1"], row["exec_q3"] = np.median(ex), *np.percentile(ex, [25, 75])
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(a.out + "_metrics.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(3).to_string())
