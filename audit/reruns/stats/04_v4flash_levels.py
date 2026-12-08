#!/usr/bin/env python3
"""V4-Flash pre-resume level classification and resume-level episode-count differences from
space/results/v4_flash_level_comparison.csv.  Writes out/v4flash_preresume_classification.csv (+ summary, resume-level tables)."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
d = pd.read_csv(Path.home() / "work/rtp-repro/space/results/v4_flash_level_comparison.csv")
pre = d[d.category == "before_resume"].copy()

def cls(r):  # by ratio of released/trace
    if pd.isna(r): return "no_discovery_value"
    if abs(r - 2.0) < 1e-9: return "exactly_2x"
    if abs(r - 1.0) < 1e-9: return "equal"
    return "other"
pre["class_by_disc_steps"] = pre.disc_ratio.map(cls)
pre["class_by_total_steps"] = pre.total_ratio.map(cls)
pre.to_csv(HERE / "out/v4flash_preresume_classification.csv", index=False)
rows = []
rows.append(dict(table="pre-resume levels", quantity="n levels (category==before_resume)", value=len(pre)))
for col in ("class_by_disc_steps", "class_by_total_steps"):
    for k, v in pre[col].value_counts().items():
        rows.append(dict(table="pre-resume levels", quantity=f"{k} [{col}]", value=int(v)))
for _, r in pre[(pre.class_by_disc_steps != "exactly_2x") | (pre.class_by_total_steps != "exactly_2x")].iterrows():
    rows.append(dict(table="pre-resume non-2x detail", quantity=f"{r.game}/{r.cohort}/L{r.level}",
                     value=f"total {r.trace_total_steps:g}->{r.released_total_steps:g} (x{r.total_ratio:.4g}); disc {r.trace_disc_steps:g}->{r.released_disc_steps:g} (x{r.disc_ratio:.4g}); n_eps {r.trace_n_eps}->{r.released_n_eps}"))
res = d[d.category == "at_resume"]
rows.append(dict(table="at-resume levels", quantity="n levels", value=len(res)))
rows.append(dict(table="at-resume levels", quantity="released n_eps > trace n_eps", value=int((res.released_n_eps > res.trace_n_eps).sum())))
rows.append(dict(table="at-resume levels", quantity="released n_eps < trace n_eps", value=int((res.released_n_eps < res.trace_n_eps).sum())))
rows.append(dict(table="at-resume levels", quantity="released n_eps == trace n_eps", value=int((res.released_n_eps == res.trace_n_eps).sum())))
rows.append(dict(table="at-resume levels", quantity="sum trace_n_eps / released_n_eps", value=f"{res.trace_n_eps.sum()} / {res.released_n_eps.sum()}"))
rows.append(dict(table="at-resume levels", quantity="total_ratio==1 (total steps equal)", value=int((res.total_ratio == 1).sum())))
rows.append(dict(table="at-resume levels", quantity="discovery value present in both / differs / equal / missing", value=f"{int(res.disc_ratio.notna().sum())} / {int((res.disc_ratio.dropna().round(9)!=1).sum())} / {int((res.disc_ratio.dropna().round(9)==1).sum())} / {int(res.disc_ratio.isna().sum())}"))
aft = d[d.category == "after_resume"]
rows.append(dict(table="after-resume levels", quantity="n levels / total_ratio==1 / n_eps equal / disc_ratio==1", value=f"{len(aft)} / {int((aft.total_ratio==1).sum())} / {int((aft.trace_n_eps==aft.released_n_eps).sum())} / {int((aft.disc_ratio==1).sum())} (of {int(aft.disc_ratio.notna().sum())} with disc)"))
rows.append(dict(table="not-resumed", quantity="n levels (zelda/vgfmri3)", value=int((d.category=='not_resumed').sum())))
rows.append(dict(table="all", quantity="n resumed game-cohorts", value=int(d[d.category!='not_resumed'].groupby(['game','cohort']).ngroups)))
rows.append(dict(table="all", quantity="n game-cohorts", value=int(d.groupby(['game','cohort']).ngroups)))
S = pd.DataFrame(rows); S.to_csv(HERE / "out/v4flash_summary_table.csv", index=False)
res.to_csv(HERE / "out/v4flash_at_resume_levels.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 140)
print(S.to_string(index=False))
print(res[["game","cohort","level","trace_n_eps","released_n_eps","trace_disc_steps","released_disc_steps","disc_ratio"]].to_string(index=False))
