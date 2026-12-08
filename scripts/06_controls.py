"""Controls that isolate the causes of released-vs-rebuilt differences (PC + EZ warmup EMD, log1p)."""
import json, numpy as np, pandas as pd
from scipy.stats import wasserstein_distance as W1
from analysis.behavioral import plots as P
def load(p):
    d = pd.read_csv(p)
    for c in ("episode_steps", "episode_outcomes"): d[c] = d[c].apply(json.loads)
    return d
R = load("out/episodes_rebuilt.csv"); T = load("data/results/behavioral/retained-episode-table.csv")
EZ = load("out/ez_with_warmup.csv")
R = pd.concat([R[R.agent_type != "ez"], EZ], ignore_index=True)  # all rebuilt-table controls carry EZ warmup rows (patched exporter)
FL = "deepseek/deepseek-v4-flash"
def emds(df):
    sv = P.derive_survival(df, include_ez_curriculum=True); s1 = sv[sv.observed == 1]
    h = np.log1p(s1[s1.model == "Human"].discovery_steps.astype(float).values)
    out = {}
    for m in ["DDQN", "EfficientZero", "EMPA"] + P.ALL_LLM_MODELS:
        s = P._select_agent(s1, m, "llm" if "/" in m else None)
        out[P.LLM_SHORT.get(m, m)] = round(W1(h, np.log1p(s.discovery_steps.astype(float).values)), 3)
    return out
def llm_hc(d): return (d.agent_type == "llm") & (d.rationale_mode == "copied-reasoning") & (d.suggestion_level == "elaborate")
rows = {}
rows["A released table (as shipped)"] = emds(T)
# B: released, drop duplicated zelda/vgfmri3 Flash instance
dup = T[llm_hc(T) & (T.model == FL) & (T.game == "zelda") & (T.cohort == "vgfmri3")].instance_id.unique()
rows[f"B released, Flash zelda-v3 duplicate instance {dup[1]} dropped"] = emds(T[T.instance_id != dup[1]])
# C: released, Flash headline rows replaced by rebuilt Flash rows
rows["C released, Flash replaced by rebuilt Flash"] = emds(pd.concat([T[~((T.model == FL) & llm_hc(T))], R[(R.model == FL) & llm_hc(R)]]))
# D: rebuilt, human rows replaced by released human rows
rows["D rebuilt, humans from released table"] = emds(pd.concat([R[R.agent_type != "human"], T[T.agent_type == "human"]]))
# E: rebuilt, DDQN replaced by released (sampled) DDQN
rows["E rebuilt, DDQN from released (sampled) table"] = emds(pd.concat([R[R.agent_type != "ddqn"], T[T.agent_type == "ddqn"]]))
# F: all together: released humans + released DDQN + rebuilt others (should be released numbers, except Flash)
rows["F rebuilt LRM/EZ/EMPA + released humans + released DDQN"] = emds(pd.concat([R[~R.agent_type.isin(["human", "ddqn"])], T[T.agent_type.isin(["human", "ddqn"])]]))
rows["G rebuilt (as built, EZ with warmup)"] = emds(pd.concat([R[R.agent_type != "ez"], EZ]))
df = pd.DataFrame(rows).T
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); print(df.to_string())
df.to_csv("out/controls_emd.csv")
# Qwen-9B row present only in released table
q = "qwen/qwen3.5-9b"
sel = lambda d: d[(d.model == q) & llm_hc(d) & (d.level <= 8)]
kr = set(zip(sel(R).game, sel(R).cohort, sel(R).level)); kt = {(g, c, l): (s, o) for g, c, l, s, o in zip(sel(T).game, sel(T).cohort, sel(T).level, sel(T).episode_steps, sel(T).episode_outcomes)}
for k in set(kt) - kr: print("Qwen-9B row only in released:", k, kt[k])
