#!/usr/bin/env python3
"""Point estimates of every metric for every agent (unit weights) + validation against the old audit2 outputs.
Writes out/slots.csv, out/point_estimates.csv, out/validation_vs_audit2.csv"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import rtp_lib as L

OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
AUDIT = Path.home() / "work/rtp-repro/audit2/behavior-stats/out"

df = L.load_episodes()
slots = L.build_slots(df)
slots.to_csv(OUT / "slots.csv", index=False)
print("slots", slots.shape, flush=True)
print(slots.groupby(["label", "status"]).size().unstack(fill_value=0).loc[L.AGENT_LABELS].to_string())

ad = {lab: L.AgentData(slots[slots.label == lab]) for lab in L.AGENT_LABELS}
rows = []
t0 = time.time()
for lab in L.AGENT_LABELS[1:]:
    m = L.point_metrics(ad[lab], np.ones(ad[lab].n), ad["Human"], np.ones(ad["Human"].n))
    m["agent"] = lab
    rows.append(m)
pt = pd.DataFrame(rows).set_index("agent")
pt.to_csv(OUT / "point_estimates.csv")
print("point estimates computed in %.1fs" % (time.time() - t0))

# ---------- validation vs audit2 (inv5 metrics summary; inv4 engine-frame EMD)
old = pd.read_csv(AUDIT / "inv5_metrics_summary.csv").set_index("agent")
chk = []
mp = {"EMD_PC": "EMD_PC"}
for H in L.HS:
    mp[f"EMD_cap_{H}"] = f"EMD_cens_{H}"
    mp[f"P_{H}"] = f"P_win_le_{H}"
    mp[f"RMST_{H}"] = f"RMST_log1p_{H}"
mp["EMD_KM_4500"] = "EMD_KM_imp_4500"
for new, o in mp.items():
    for lab in L.AGENT_LABELS[1:]:
        chk.append(dict(metric=new, old_name=o, agent=lab, new=pt.loc[lab, new], old=old.loc[lab, o],
                        absdiff=abs(pt.loc[lab, new] - old.loc[lab, o])))
# abs RMST diff 1125
for lab in L.AGENT_LABELS[1:]:
    chk.append(dict(metric="RMSTdiff_1125", old_name="abs_RMST_log1p_diff_1125", agent=lab, new=pt.loc[lab, "RMSTdiff_1125"],
                    old=old.loc[lab, "abs_RMST_log1p_diff_1125"], absdiff=abs(pt.loc[lab, "RMSTdiff_1125"] - old.loc[lab, "abs_RMST_log1p_diff_1125"])))
b = pd.read_csv(AUDIT / "inv4_budget_sensitivity.csv").set_index("agent")
for lab in L.AGENT_LABELS[1:]:
    short = {"EfficientZero (+warmup)": "EfficientZero"}.get(lab, lab)
    chk.append(dict(metric="EMD_PC_frames", old_name="inv4 EMD_engine_frames", agent=lab, new=pt.loc[lab, "EMD_PC_frames"],
                    old=b.loc[short, "EMD_engine_frames"], absdiff=abs(pt.loc[lab, "EMD_PC_frames"] - b.loc[short, "EMD_engine_frames"])))
chk = pd.DataFrame(chk)
chk.to_csv(OUT / "validation_vs_audit2.csv", index=False)
print("max abs diff vs audit2 per metric:")
print(chk.groupby("metric").absdiff.max().to_string())
