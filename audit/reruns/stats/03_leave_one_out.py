#!/usr/bin/env python3
"""Leave-one-participant-out (32), leave-one-game-cohort-out (12) and leave-one-game-out (7) on the rebuilt table.
Metrics: paper metric EMD_PC (log1p, blocked censoring, solved only) and failure-aware EMD_cap_1125.
Writes out/loo_<kind>_metrics.csv (long), out/loo_<kind>_summary.csv (one row per drop), out/loo_<kind>_reversals.csv."""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import rtp_lib as L
HERE = Path(__file__).parent
slots = pd.read_csv(HERE / "out/slots.csv")
agents = L.AGENT_LABELS[1:]
ad = {l: L.AgentData(slots[slots.label == l].reset_index(drop=True)) for l in L.AGENT_LABELS}
sl = {l: slots[slots.label == l].reset_index(drop=True) for l in L.AGENT_LABELS}
METRICS = ["EMD_PC", "EMD_cap_1125"]

def evaluate(drop_mask_fn):
    """drop_mask_fn(label, slot_df) -> boolean array of slots to DROP (all agents and humans)."""
    w = {l: (~drop_mask_fn(l, sl[l])).astype(float) for l in L.AGENT_LABELS}
    res = {}
    for a in agents:
        m = L.point_metrics(ad[a], w[a], ad["Human"], w["Human"], hs=(1125,), clocks=("native",))
        res[a] = {k: m[k] for k in METRICS}
    return res

def order(vals, names):
    idx = sorted(range(len(names)), key=lambda i: vals[i])
    return [names[i] for i in idx]

def summarise(res, tag, full_res, rows_metrics, rev_rows):
    out = {"dropped": tag}
    for met in METRICS:
        v = {a: res[a][met] for a in agents}
        fv = {a: full_res[a][met] for a in agents}
        lrm_o, full_lrm_o = order([v[a] for a in L.LRM_LABELS], L.LRM_LABELS), order([fv[a] for a in L.LRM_LABELS], L.LRM_LABELS)
        o11, full_o11 = order([v[a] for a in agents], agents), order([fv[a] for a in agents], agents)
        ref_o, full_ref_o = order([v[a] for a in L.REFS], L.REFS), order([fv[a] for a in L.REFS], L.REFS)
        out[f"{met}|lrm_order_same"] = lrm_o == full_lrm_o
        out[f"{met}|order11_same"] = o11 == full_o11
        out[f"{met}|ref_order_same"] = ref_o == full_ref_o
        out[f"{met}|top_lrm"] = lrm_o[0]
        out[f"{met}|best_lrm_overall_vs_refs"] = o11[0]
        for r in L.REFS:
            out[f"{met}|n_lrm_closer_{L.REF_SHORT[r]}"] = int(sum(v[a] < v[r] for a in L.LRM_LABELS))
        # pairs reversed among all 11 agents relative to full order
        pos_f = {a: i for i, a in enumerate(full_o11)}; pos_d = {a: i for i, a in enumerate(o11)}
        rev = [(a, b) for a, b in itertools.combinations(agents, 2) if (pos_f[a] < pos_f[b]) != (pos_d[a] < pos_d[b])]
        out[f"{met}|n_pairs_reversed_of_55"] = len(rev)
        for a, b in rev:
            rev_rows.append(dict(dropped=tag, metric=met, pair_full_order=f"{a} < {b}" if pos_f[a] < pos_f[b] else f"{b} < {a}",
                                 agent_a=a, agent_b=b, value_a=v[a], value_b=v[b], full_value_a=fv[a], full_value_b=fv[b],
                                 involves_lrm_vs_ref=(a in L.LRM_LABELS) != (b in L.LRM_LABELS) and (a in L.REFS or b in L.REFS)))
        for a in agents:
            rows_metrics.append(dict(dropped=tag, metric=met, agent=a, value=v[a], full_value=fv[a], delta=v[a] - fv[a]))
    return out

full = evaluate(lambda l, s: np.zeros(len(s), bool))
parts = sorted(sl["Human"].instance_id.unique())
games = sorted(slots.game.unique()); gcs = sorted(slots.gc.unique())
kinds = {
    "participant": [(p, (lambda p: lambda l, s: (s.instance_id == p).values if l == "Human" else np.zeros(len(s), bool))(p)) for p in parts],
    "gamecohort": [(g, (lambda g: lambda l, s: (s.gc == g).values)(g)) for g in gcs],
    "game": [(g, (lambda g: lambda l, s: (s.game == g).values)(g)) for g in games],
}
for kind, drops in kinds.items():
    rows_m, rev_rows, summ = [], [], []
    for tag, fn in drops:
        res = evaluate(fn)
        summ.append(summarise(res, tag, full, rows_m, rev_rows))
    pd.DataFrame(rows_m).to_csv(HERE / f"out/loo_{kind}_metrics.csv", index=False)
    pd.DataFrame(rev_rows).to_csv(HERE / f"out/loo_{kind}_reversals.csv", index=False)
    S = pd.DataFrame(summ); S.to_csv(HERE / f"out/loo_{kind}_summary.csv", index=False)
    print(f"\n=== leave-one-{kind}-out ({len(drops)} drops) ===")
    for met in METRICS:
        print(f"[{met}] 8-LRM order unchanged: {int(S[met+'|lrm_order_same'].sum())}/{len(S)}; 11-agent order unchanged: {int(S[met+'|order11_same'].sum())}/{len(S)}; ref order (EMPA/EZ/DDQN) unchanged: {int(S[met+'|ref_order_same'].sum())}/{len(S)}")
        for r in L.REF_SHORT.values():
            c = S[f"{met}|n_lrm_closer_{r}"]
            print(f"   LRMs closer than {r}: min {c.min()} max {c.max()}  (counts: {dict(c.value_counts().sort_index())})")
        print("   top LRM under drops:", dict(S[met + "|top_lrm"].value_counts()))
full_df = pd.DataFrame([dict(agent=a, **full[a]) for a in agents]); full_df.to_csv(HERE / "out/loo_full_reference.csv", index=False)
print(full_df.round(4).to_string())
