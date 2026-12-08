"""I6 and row-level diff: rebuilt table vs released retained-episode-table.csv."""
import json, sys
import pandas as pd
def load(p):
    d = pd.read_csv(p)
    for c in ("episode_steps", "episode_outcomes"): d[c] = d[c].apply(json.loads)
    return d
R = load("out/episodes_rebuilt.csv"); T = load("data/results/behavioral/retained-episode-table.csv")
key = ["agent_type", "model", "rationale_mode", "suggestion_level", "instance_id", "game", "cohort", "level"]
out = []
def cmp(name, r, t, keys):
    m = r.merge(t, on=keys, how="outer", suffixes=("_r", "_t"), indicator=True)
    both = m[m._merge == "both"]
    same_steps = (both.episode_steps_r.apply(tuple) == both.episode_steps_t.apply(tuple))
    same_out = (both.episode_outcomes_r.apply(tuple) == both.episode_outcomes_t.apply(tuple))
    out.append(dict(group=name, rows_rebuilt=len(r), rows_released=len(t), matched_keys=len(both),
                    only_rebuilt=int((m._merge == "left_only").sum()), only_released=int((m._merge == "right_only").sum()),
                    steps_equal=int(same_steps.sum()), outcomes_equal=int(same_out.sum()),
                    pct_steps_equal=100 * same_steps.mean() if len(both) else float("nan"),
                    total_steps_rebuilt=sum(map(sum, r.episode_steps)), total_steps_released=sum(map(sum, t.episode_steps))))
    bad = both[~same_steps]
    if len(bad): bad[keys + ["episode_steps_r", "episode_steps_t"]].head(50).to_csv(f"out/diff_{name}.csv", index=False)
Rl = R[R.level <= 8]; Tl = T[T.level <= 8]
cmp("human", Rl[Rl.agent_type == "human"], Tl[Tl.agent_type == "human"], key)
for m in sorted(Rl[Rl.agent_type == "llm"].model.unique()):
    cmp("llm_" + m.replace("/", "_"), Rl[(Rl.model == m)], Tl[(Tl.model == m)], key)
for at in ["ddqn", "empa1", "ez"]:
    cmp(at, Rl[Rl.agent_type == at], Tl[Tl.agent_type == at], key)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
res = pd.DataFrame(out); res.to_csv("out/table_diff_summary.csv", index=False); print(res.round(2).to_string())
