#!/usr/bin/env python3
"""Readable grid tables from out/agent_cis_schemeA_B10000.csv, out/counts_grid_schemeA.csv, out/point_estimates.csv.
Writes out/grid_agent_table.csv (one row per agent x clock x H: capped EMD, KM-imputed EMD, RMST, P(win<=H) with 95% CIs),
out/grid_counts_table.csv (per clock x H x metric family: point-estimate counts of LRMs closer than DDQN / EZ / EMPA, Holm-significant
LRM-closer counts, and Holm-significant reference-closer counts), out/grid_counts_table.md."""
from pathlib import Path
import pandas as pd, numpy as np
HERE = Path(__file__).parent; OUT = HERE / "out"
A = pd.read_csv(OUT / "agent_cis_schemeA_B10000.csv").set_index(["agent", "metric"])
rows = []
import sys; sys.path.insert(0, str(HERE)); import rtp_lib as L
fmt = lambda a, m: (f"{A.loc[(a, m), 'point']:.3f} [{A.loc[(a, m), 'ci_lo']:.3f}, {A.loc[(a, m), 'ci_hi']:.3f}]")
hum = pd.read_csv(OUT / "human_cis_schemeA_B10000.csv").set_index("metric")
for clock in L.CLOCKS:
    sfx = "" if clock == "native" else "_frames"
    for H in L.HS:
        hp, hr = hum.loc[f"P_H_human_{H}{sfx}"], hum.loc[f"RMST_H_human_{H}{sfx}"]
        rows.append(dict(clock=clock, H=H, agent="Human (reference)", capped_EMD="", KM_imputed_EMD="", RMST_log1p=f"{hr.point:.3f} [{hr.ci_lo:.3f}, {hr.ci_hi:.3f}]",
                         P_win_le_H=f"{hp.point:.3f} [{hp.ci_lo:.3f}, {hp.ci_hi:.3f}]", capped_EMD_excl_never_reached=""))
        for a in L.AGENT_LABELS[1:]:
            rows.append(dict(clock=clock, H=H, agent=a, capped_EMD=fmt(a, f"EMD_cap_{H}{sfx}"), KM_imputed_EMD=fmt(a, f"EMD_KM_{H}{sfx}"),
                             RMST_log1p=fmt(a, f"RMST_{H}{sfx}"), P_win_le_H=fmt(a, f"P_{H}{sfx}"),
                             capped_EMD_excl_never_reached=fmt(a, f"EMD_capexcl_{H}{sfx}"),
                             abs_RMST_gap_to_human=fmt(a, f"RMSTdiff_{H}{sfx}"), abs_P_gap_to_human=fmt(a, f"Pdiff_{H}{sfx}")))
pd.DataFrame(rows).to_csv(OUT / "grid_agent_table.csv", index=False)

C = pd.read_csv(OUT / "counts_grid_schemeA.csv"); C = C[C.B == 10000]
fam = {"EMD_cap": "capped EMD", "EMD_capexcl": "capped EMD, never-reached excluded", "EMD_KM": "KM-imputed EMD", "RMSTdiff": "|RMST gap|", "Pdiff": "|P(win<=H) gap|"}
recs = []
for _, r in C.iterrows():
    m = r.metric
    if m in ("EMD_PC", "EMD_PC_frames"):
        base, clock, H = m, "frames" if m.endswith("frames") else "native", "solved-only"
    else:
        clock = "frames" if m.endswith("_frames") else "native"
        parts = m.replace("_frames", "").rsplit("_", 1); base, H = parts[0], parts[1]
    recs.append(dict(metric=m, family=fam.get(base, "paper metric (solved-only log1p EMD)"), clock=clock, H=H, reference=r.reference,
                     n_lrm_closer_point=r.n_lrm_closer_point, n_sig_holm_lrm_closer=r.n_sig_holm_lrm_closer, n_sig_holm_ref_closer=r.n_sig_holm_ref_closer,
                     n_ci_excl0_lrm_closer=r.n_ci_excludes0_lrm_closer, lrms_not_closer=r.lrms_not_closer))
R = pd.DataFrame(recs)
R.to_csv(OUT / "grid_counts_table.csv", index=False)
R["ref"] = R.reference.map({"DDQN": "DDQN", "EfficientZero (+warmup)": "EZ+warmup", "EMPA": "EMPA"})
R["cell"] = R.n_lrm_closer_point.astype(str) + "/8 (Holm " + R.n_sig_holm_lrm_closer.astype(str) + ")"
P = R.pivot_table(index=["family", "clock", "H"], columns="ref", values="cell", aggfunc="first").reset_index()
P["H"] = P.H.astype(str)
order = {"paper metric (solved-only log1p EMD)": 0, "capped EMD": 1, "KM-imputed EMD": 2, "|RMST gap|": 3, "|P(win<=H) gap|": 4, "capped EMD, never-reached excluded": 5}
P["o"] = P.family.map(order); P["hn"] = pd.to_numeric(P.H, errors="coerce").fillna(0)
P = P.sort_values(["o", "clock", "hn"]).drop(columns=["o", "hn"])
P[["family", "clock", "H", "DDQN", "EZ+warmup", "EMPA"]].to_csv(OUT / "grid_counts_pivot.csv", index=False)
with open(OUT / "grid_counts_table.md", "w") as f:
    f.write("| family | clock | H | vs DDQN | vs EZ+warmup | vs EMPA |\n|---|---|---|---|---|---|\n")
    for _, r in P.iterrows():
        f.write(f"| {r.family} | {r.clock} | {r.H} | {r.DDQN} | {r['EZ+warmup']} | {r.EMPA} |\n")
print(open(OUT / "grid_counts_table.md").read())
