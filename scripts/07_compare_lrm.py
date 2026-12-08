"""Headline-condition LRM rows: rebuilt vs released, keyed on (model, game, cohort, level) since instance_ids use different hashes."""
import json, pandas as pd
def load(p):
    d = pd.read_csv(p)
    for c in ("episode_steps", "episode_outcomes"): d[c] = d[c].apply(json.loads)
    return d
R = load("out/episodes_rebuilt.csv"); T = load("data/results/behavioral/retained-episode-table.csv")
rows = []
for m in sorted(R[R.agent_type == "llm"].model.unique()):
    sel = lambda d: d[(d.model == m) & (d.rationale_mode == "copied-reasoning") & (d.suggestion_level == "elaborate") & (d.level <= 8)]
    r, t = sel(R), sel(T)
    k = lambda d: {(g, c, l): (tuple(s), tuple(o)) for g, c, l, s, o in zip(d.game, d.cohort, d.level, d.episode_steps, d.episode_outcomes)}
    kr, kt = k(r), k(t); common = set(kr) & set(kt)
    rows.append(dict(model=m, rebuilt_rows=len(kr), released_rows=len(kt), released_instances=t.groupby(["game", "cohort"]).instance_id.nunique().sum(),
                     rebuilt_instances=r.groupby(["game", "cohort"]).instance_id.nunique().sum(),
                     only_rebuilt=len(set(kr) - set(kt)), only_released=len(set(kt) - set(kr)),
                     steps_differ=sum(kr[x][0] != kt[x][0] for x in common), outcomes_differ=sum(kr[x][1] != kt[x][1] for x in common)))
d = pd.DataFrame(rows); d.to_csv("results/lrm_rows_compare.csv", index=False); print(d.to_string())
