#!/usr/bin/env python3
"""Investigation 4: Budgets, protocol fairness, and alternative efficiency metrics.

Streams raw traces (193 LRM replays, 192 human replays, 88 DDQN runs, 12 EZ CSVs,
162 EMPA JSONs) one file at a time with <100 MB peak RAM and recomputes learning
efficiency and rankings under multiple transparent budget definitions.
"""

from __future__ import annotations

import gc
import gzip
import json
import os
import resource
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "upstream").is_dir():
    sys.path.insert(0, str(ROOT / "upstream"))

from analysis.behavioral import plots as P  # noqa: E402
from data.game_ids import game_identity  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", ROOT / "out"))
BEHAVIOR_DIR = DATA_DIR / "behavior"
REBUILT_WARMUP_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"

LRM_MODELS = P.ALL_LLM_MODELS
LRM_SHORT = P.LLM_SHORT


def stream_json_select(
    path: Path,
    skip_keys: set[str],
    step_keep_fn=None,
) -> dict:
    """Stream top-level JSON object from .gz without allocating skipped huge arrays."""
    dec = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        buf = ""

        def ensure(n: int = 65536) -> None:
            nonlocal buf
            while len(buf) < n:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                buf += chunk

        def skip_ws() -> None:
            nonlocal buf
            while True:
                buf = buf.lstrip()
                if buf:
                    break
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                buf += chunk

        def skip_json_value() -> None:
            nonlocal buf
            skip_ws()
            if not buf:
                return
            if buf[0] not in "{[":
                ensure(4096)
                _, idx = dec.raw_decode(buf)
                buf = buf[idx:]
                return
            depth = 0
            in_str = False
            esc = False
            i = 0
            while True:
                if i >= len(buf):
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        buf = ""
                        return
                    buf = chunk
                    i = 0
                c = buf[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c in "{[":
                        depth += 1
                    elif c in "}]":
                        depth -= 1
                        if depth == 0:
                            buf = buf[i + 1 :]
                            return
                i += 1

        skip_ws()
        assert buf[0] == "{", f"Expected object start in {path}"
        buf = buf[1:]
        out: dict = {}
        while True:
            skip_ws()
            if not buf or buf[0] == "}":
                break
            if buf[0] == ",":
                buf = buf[1:]
                skip_ws()
            ensure(1024)
            key, idx = dec.raw_decode(buf)
            buf = buf[idx:]
            skip_ws()
            assert buf[0] == ":"
            buf = buf[1:]
            skip_ws()
            if key in skip_keys:
                if key == "states" and "steps" in out and "meta" in out:
                    break
                skip_json_value()
            elif key == "steps" and step_keep_fn is not None:
                assert buf[0] == "["
                buf = buf[1:]
                kept = []
                while True:
                    skip_ws()
                    if buf[0] == "]":
                        buf = buf[1:]
                        break
                    if buf[0] == ",":
                        buf = buf[1:]
                        skip_ws()
                    while True:
                        try:
                            st, idx = dec.raw_decode(buf)
                            buf = buf[idx:]
                            break
                        except json.JSONDecodeError:
                            chunk = f.read(1024 * 1024)
                            if not chunk:
                                raise
                            buf += chunk
                    item = step_keep_fn(st)
                    if item is not None:
                        kept.append(item)
                out["steps"] = kept
            else:
                while True:
                    try:
                        val, idx = dec.raw_decode(buf)
                        buf = buf[idx:]
                        break
                    except json.JSONDecodeError:
                        chunk = f.read(1024 * 1024)
                        if not chunk:
                            raise
                        buf += chunk
                out[key] = val
    return out


def parse_dt_str(s: str | None) -> float | None:
    if not s:
        return None
    for fmt in ("%Y%m%d_%H%M%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    return None


def _keep_lrm_step(st: dict) -> dict | None:
    act = st.get("action", "")
    if act.startswith("_"):
        return None
    return {
        "step": st.get("step"),
        "level": st.get("level"),
        "attempt": st.get("attempt"),
        "state_index": st.get("state_index"),
        "action": act,
        "won": st.get("won"),
        "lose": st.get("lose"),
        "realworld_ts": st.get("realworld_ts"),
        "input_tokens": st.get("input_tokens"),
        "output_tokens": st.get("output_tokens"),
        "reasoning_tokens": st.get("reasoning_tokens"),
        "call_cost": st.get("call_cost"),
        "num_llm_calls": st.get("num_llm_calls"),
        "n_parse_retries": len(st.get("parse_retries") or []),
        "crash_reason": st.get("crash_reason"),
        "conversation_length": st.get("conversation_length"),
        "rationale_chars": len(st.get("rationale") or ""),
    }


def scan_lrm_replays(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream all 193 LRM replay files for run-level and level-level metadata."""
    # Map (model, rationale_mode, suggestion_level, game, cohort, level) -> episode_frames list from rebuilt CSV
    lrm_df = raw_df[(raw_df.agent_type == "llm") & (raw_df.level <= 8)].copy()
    lrm_df["episode_frames_list"] = lrm_df["episode_frames"].apply(
        lambda x: json.loads(x) if isinstance(x, str) else x
    )
    frames_lookup = {}
    for _, r in lrm_df.iterrows():
        frames_lookup[(r["model"], r["rationale_mode"], r["suggestion_level"], r["game"], r["cohort"], int(r["level"]))] = (
            r["episode_steps"], r["episode_frames_list"], r["episode_outcomes"]
        )

    files = sorted((BEHAVIOR_DIR / "lrm").rglob("*.generative.replay.json.gz"))
    run_rows = []
    lvl_rows = []

    for i, path in enumerate(files):
        d = stream_json_select(
            path,
            skip_keys={"states", "system_prompt", "discovery_order"},
            step_keep_fn=_keep_lrm_step,
        )
        meta = d.get("meta", {})
        game, cohort = game_identity(d["game"])
        model = meta.get("model", d.get("model"))
        rm = meta.get("rationale_mode")
        sl = meta.get("suggestion_level")
        seed = meta.get("seed")
        steps = d.get("steps", [])

        timestamps = [s["realworld_ts"] for s in steps if s.get("realworld_ts") is not None]
        wall_active_s = 0.0
        resume_gaps = 0
        for t0, t1 in zip(timestamps, timestamps[1:]):
            dt = t1 - t0
            if 0 <= dt <= 300.0:
                wall_active_s += dt
            elif dt > 300.0:
                resume_gaps += 1

        ts_span_s = (timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
        t_start = parse_dt_str(d.get("started_at"))
        t_end = parse_dt_str(d.get("finished_at"))
        header_span_s = (t_end - t_start) if (t_start and t_end) else np.nan

        n_parse_retries = sum(s["n_parse_retries"] for s in steps)
        n_llm_calls = sum(s.get("num_llm_calls") or 1 for s in steps)
        crash_reasons = [s["crash_reason"] for s in steps if s.get("crash_reason")]
        wait_count = sum(1 for s in steps if s.get("action") == "wait")
        reset_count = sum(1 for s in steps if s.get("action") == "reset")
        empty_action_count = sum(1 for s in steps if not s.get("action"))
        reasoning_chars = sum(s["rationale_chars"] for s in steps)
        max_tokens = meta.get("max_tokens")
        saturated_steps = sum(
            1 for s in steps
            if max_tokens and (s.get("output_tokens") or 0) >= max_tokens
        )
        conv_lens = [s["conversation_length"] for s in steps if s.get("conversation_length") is not None]
        truncations = sum(1 for a, b in zip(conv_lens, conv_lens[1:]) if b < a)

        # Partition steps by level (0..8) in chronological order, then slice by ref_steps
        steps_by_lvl: dict[int, list[dict]] = defaultdict(list)
        for s in steps:
            lvl = int(s["level"])
            if 0 <= lvl <= 8:
                steps_by_lvl[lvl].append(s)

        # Verify against frames_lookup & compute blocked-curriculum discovery metrics
        first_fail = None
        for lvl in range(9):
            if lvl not in steps_by_lvl:
                if first_fail is None:
                    first_fail = lvl
                continue
            lvl_steps = steps_by_lvl[lvl]
            key = (model, rm, sl, game, cohort, lvl)
            ref = frames_lookup.get(key)
            if ref is not None:
                ref_steps, ref_frames, ref_outcomes = ref
                assert sum(ref_steps) == len(lvl_steps), (
                    f"Level step total mismatch {key}: {len(lvl_steps)} vs {sum(ref_steps)}"
                )
                eps = []
                pos = 0
                for n_ep in ref_steps:
                    eps.append(lvl_steps[pos : pos + n_ep])
                    pos += n_ep
                ep_frames_list = ref_frames
                outcomes = ref_outcomes
            else:
                eps = [lvl_steps]
                ep_frames_list = [len(lvl_steps) * 4]
                outcomes = [
                    "win" if any(s.get("won") is True for s in lvl_steps)
                    else "loss" if any(s.get("lose") is True for s in lvl_steps)
                    else "incomplete"
                ]

            streak = 0
            mastered = False
            for o in outcomes:
                streak = streak + 1 if o == "win" else 0
                if streak >= 2:
                    mastered = True
                    break

            censored_prior = first_fail is not None and lvl > first_fail
            if not mastered and first_fail is None:
                first_fail = lvl

            if "win" in outcomes:
                disc_dec = disc_nonwait = disc_frames = disc_eps = 0
                disc_wall_s = 0.0
                disc_in_tok = disc_out_tok = disc_reas_tok = disc_reas_chars = disc_calls = 0
                disc_cost = 0.0
                prev_ts = None
                for grp, ef, o in zip(eps, ep_frames_list, outcomes):
                    disc_eps += 1
                    disc_dec += len(grp)
                    disc_nonwait += sum(1 for s in grp if s.get("action") != "wait")
                    disc_frames += int(ef)
                    disc_in_tok += sum(s.get("input_tokens") or 0 for s in grp)
                    disc_out_tok += sum(s.get("output_tokens") or 0 for s in grp)
                    disc_reas_tok += sum(s.get("reasoning_tokens") or 0 for s in grp)
                    disc_cost += sum(s.get("call_cost") or 0.0 for s in grp)
                    disc_reas_chars += sum(s["rationale_chars"] for s in grp)
                    disc_calls += sum(s.get("num_llm_calls") or 1 for s in grp)
                    for s in grp:
                        ts = s.get("realworld_ts")
                        if ts is not None:
                            if prev_ts is not None and 0 <= (ts - prev_ts) <= 300.0:
                                disc_wall_s += ts - prev_ts
                            prev_ts = ts
                    if o == "win":
                        break

                lvl_rows.append({
                    "model": model,
                    "short_model": LRM_SHORT.get(model, model),
                    "rationale_mode": rm,
                    "suggestion_level": sl,
                    "game": game,
                    "cohort": cohort,
                    "level": lvl,
                    "observed_pc": not censored_prior,
                    "disc_decisions": disc_dec,
                    "disc_nonwait": disc_nonwait,
                    "disc_frames": disc_frames,
                    "disc_episodes": disc_eps,
                    "disc_wall_s": disc_wall_s,
                    "disc_game_s": disc_frames * 0.05,
                    "disc_input_tokens": disc_in_tok,
                    "disc_output_tokens": disc_out_tok,
                    "disc_reasoning_tokens": disc_reas_tok,
                    "disc_cost": disc_cost,
                    "disc_reasoning_chars": disc_reas_chars,
                    "disc_llm_calls": disc_calls,
                })

        cmd = str(meta.get("command", ""))
        run_rows.append({
            "file": path.name,
            "model": model,
            "short_model": LRM_SHORT.get(model, model),
            "rationale_mode": rm,
            "suggestion_level": sl,
            "game": game,
            "cohort": cohort,
            "seed": seed,
            "resumed_at_level": meta.get("resumed_at_level"),
            "resumed_from_steps": meta.get("resumed_from_steps"),
            "api_budget": meta.get("api_budget"),
            "max_tokens": max_tokens,
            "run_token_budget": meta.get("run_token_budget"),
            "total_frame_budget": 4500 if "total_frame_budget=4500" in cmd else None,
            "max_consecutive_losses": 7 if "max_consecutive_losses=7" in cmd else None,
            "idle_frames": 3 if "idle_frames=3" in cmd else None,
            "context_usage_fraction": meta.get("context_usage_fraction"),
            "final_level": d.get("final_level"),
            "outcome": d.get("outcome"),
            "total_steps": d.get("total_steps"),
            "recorded_steps": len(steps),
            "cumulative_wins": d.get("cumulative_wins"),
            "cumulative_losses": d.get("cumulative_losses"),
            "total_input_tokens": d.get("total_input_tokens"),
            "total_output_tokens": d.get("total_output_tokens"),
            "total_reasoning_tokens": d.get("total_reasoning_tokens"),
            "total_cost": d.get("total_cost"),
            "wall_active_s": wall_active_s,
            "ts_span_s": ts_span_s,
            "header_span_s": header_span_s,
            "resume_gaps": resume_gaps,
            "n_parse_retries": n_parse_retries,
            "n_llm_calls": n_llm_calls,
            "saturated_steps": saturated_steps,
            "truncations": truncations,
            "wait_count": wait_count,
            "reset_count": reset_count,
            "empty_action_count": empty_action_count,
            "reasoning_chars": reasoning_chars,
            "crash_reason": ",".join(crash_reasons) if crash_reasons else "",
        })
        del d, steps
        if (i + 1) % 40 == 0:
            gc.collect()

    return pd.DataFrame(run_rows), pd.DataFrame(lvl_rows)


def scan_human_replays(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream all 192 human elaborate replays for keypress onsets, frames, and wall-clock."""
    h_df = raw_df[(raw_df.model == "Human") & (raw_df.level <= 8)].copy()
    h_df["episode_frames_list"] = h_df["episode_frames"].apply(
        lambda x: json.loads(x) if isinstance(x, str) else x
    )
    h_lookup = {}
    for _, r in h_df.iterrows():
        h_lookup[(r["instance_id"], r["game"], r["cohort"], int(r["level"]))] = (
            r["episode_steps"], r["episode_frames_list"], r["episode_outcomes"]
        )

    files = sorted((BEHAVIOR_DIR / "human").rglob("elaborate.human.replay.json.gz"))
    play_rows = []
    lvl_rows = []

    for i, path in enumerate(files):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        game, cohort = game_identity(d["game"])
        subject = d["subject"]
        plays = d.get("plays", [])

        by_lvl = defaultdict(list)
        for p in plays:
            if int(p["run_id"]) == 0:
                continue
            lvl = int(p["level_id"])
            if 0 <= lvl <= 8:
                by_lvl[lvl].append(p)

        first_fail = None
        for lvl in range(9):
            if lvl not in by_lvl:
                if first_fail is None:
                    first_fail = lvl
                continue
            p_list = by_lvl[lvl]
            ref = h_lookup[(subject, game, cohort, lvl)]
            ref_steps, ref_frames, ref_outcomes = ref
            assert len(p_list) == len(ref_steps), f"Human ep mismatch {(subject, game, cohort, lvl)}"

            ep_metrics = []
            for p, kf, nf, out_str in zip(p_list, ref_steps, ref_frames, ref_outcomes):
                n_keydowns = len(p.get("keydowns") or [])
                n_actions = len(p.get("actions") or [])
                dur_s = float(p["end_time"] - p["start_time"]) if (p.get("end_time") and p.get("start_time")) else nf * 0.05
                win_flag = out_str == "win"
                ep_metrics.append((int(kf), int(nf), n_keydowns, n_actions, dur_s, win_flag))
                play_rows.append({
                    "subject": subject,
                    "game": game,
                    "cohort": cohort,
                    "level": lvl,
                    "outcome": out_str,
                    "keypress_frames": int(kf),
                    "frames": int(nf),
                    "keydowns": n_keydowns,
                    "actions": n_actions,
                    "dur_s": dur_s,
                })

            streak = 0
            mastered = False
            for o in ref_outcomes:
                streak = streak + 1 if o == "win" else 0
                if streak >= 2:
                    mastered = True
                    break
            censored_prior = first_fail is not None and lvl > first_fail
            if not mastered and first_fail is None:
                first_fail = lvl

            if any(m[5] for m in ep_metrics):
                dk = df = dkd = da = dw = de = 0
                for kf, nf, kd, na, ds, wf in ep_metrics:
                    de += 1
                    dk += kf
                    df += nf
                    dkd += kd
                    da += na
                    dw += ds
                    if wf:
                        break
                lvl_rows.append({
                    "subject": subject,
                    "game": game,
                    "cohort": cohort,
                    "level": lvl,
                    "observed_pc": not censored_prior,
                    "disc_keypress_frames": dk,
                    "disc_frames": df,
                    "disc_keydowns": dkd,
                    "disc_actions": da,
                    "disc_episodes": de,
                    "disc_wall_s": dw,
                })

        del d, plays
        if (i + 1) % 40 == 0:
            gc.collect()

    return pd.DataFrame(play_rows), pd.DataFrame(lvl_rows)


def compute_cumulative_run_discovery(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative steps from start of level 0 to first win on level L (not reset per level)."""
    rows = []
    group_keys = ["agent_type", "model", "rationale_mode", "suggestion_level", "instance_id", "game", "cohort"]
    for keys, gdf in raw_df.groupby(group_keys):
        agent_type, model, rm, sl, inst, game, cohort = keys
        if agent_type == "llm" and (rm, sl) != P.LLM_VARIANT:
            continue
        warm = 0
        if agent_type == "ez":
            warm = int(gdf[gdf["level"] > 8]["episode_steps"].apply(sum).sum())
        gl = gdf[gdf["level"] <= 8].sort_values("level")
        cum_run = warm
        for lvl in range(9):
            lr = gl[gl["level"] == lvl]
            if len(lr) == 0:
                break
            steps_list = lr.iloc[0]["episode_steps"]
            outs_list = lr.iloc[0]["episode_outcomes"]
            won_lvl = False
            c_tmp = cum_run
            for s, o in zip(steps_list, outs_list):
                c_tmp += s
                if o == "win" and not won_lvl:
                    won_lvl = True
                    rows.append({
                        "agent_type": agent_type,
                        "model": model,
                        "instance_id": inst,
                        "game": game,
                        "cohort": cohort,
                        "level": lvl,
                        "cum_run_steps": c_tmp,
                    })
                    break
            if not P.has_consecutive_wins(outs_list, 2):
                break
            # Advance cumulative clock to 2nd consecutive win (blocked curriculum advancement point)
            streak = 0
            for s, o in zip(steps_list, outs_list):
                cum_run += s
                streak = streak + 1 if o == "win" else 0
                if streak >= 2:
                    break
    return pd.DataFrame(rows)


def compute_episode_count_discovery(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Attempts (episodes) up to first win per level under PC blocked censoring."""
    surv = P.derive_survival(raw_df, include_ez_curriculum=True, censor_after_failure=True, consecutive_wins_required=2)
    lookup = {}
    for _, r in raw_df[raw_df["level"] <= 8].iterrows():
        key = (r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"], r["level"])
        ep_cnt = None
        for i, o in enumerate(r["episode_outcomes"], 1):
            if o == "win":
                ep_cnt = i
                break
        lookup[key] = ep_cnt

    obs = surv[surv["observed"] == 1].copy()
    obs["disc_episodes"] = [
        lookup.get((r.agent_type, r.model, r.rationale_mode, r.suggestion_level, r.instance_id, r.game, r.cohort, r.level))
        for r in obs.itertuples()
    ]
    return obs


def emd_log1p(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return float(wasserstein_distance(np.log1p(a), np.log1p(b)))


def main() -> None:
    raw_df = P.load_data(REBUILT_WARMUP_CSV)

    print("=== 1. Streaming 193 LRM replays ===", flush=True)
    lrm_runs, lrm_lvls = scan_lrm_replays(raw_df)
    lrm_runs.to_csv(OUT_DIR / "inv4_lrm_run_metadata.csv", index=False)
    lrm_lvls.to_csv(OUT_DIR / "inv4_lrm_level_discovery.csv", index=False)
    print(f"Scanned {len(lrm_runs)} LRM runs, {len(lrm_lvls)} solved LRM level rows (peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MB)", flush=True)

    cr_runs = lrm_runs[(lrm_runs.rationale_mode == "copied-reasoning") & (lrm_runs.suggestion_level == "elaborate")]
    ao_runs = lrm_runs[(lrm_runs.rationale_mode == "action-only") & (lrm_runs.suggestion_level == "elaborate")]
    print(f"Copied-reasoning/elaborate runs: {len(cr_runs)}, action-only/elaborate: {len(ao_runs)}, other: {len(lrm_runs)-len(cr_runs)-len(ao_runs)}")

    lrm_summary = (
        cr_runs.groupby("short_model", as_index=False)
        .agg(
            runs=("file", "count"),
            resumed_runs=("resumed_at_level", lambda s: int(s.notna().sum())),
            api_budget_vals=("api_budget", lambda s: ",".join(map(str, sorted(s.dropna().unique())))),
            max_tokens_vals=("max_tokens", lambda s: ",".join(map(str, sorted(s.dropna().unique().astype(int))))),
            total_steps_sum=("total_steps", "sum"),
            total_wins_sum=("cumulative_wins", "sum"),
            total_losses_sum=("cumulative_losses", "sum"),
            input_tok_M=("total_input_tokens", lambda s: s.sum() / 1e6),
            output_tok_M=("total_output_tokens", lambda s: s.sum() / 1e6),
            reasoning_tok_M=("total_reasoning_tokens", lambda s: s.sum() / 1e6),
            cost_usd=("total_cost", "sum"),
            wall_active_h=("wall_active_s", lambda s: s.sum() / 3600.0),
            wall_active_med_min=("wall_active_s", lambda s: np.median(s) / 60.0),
            parse_retries=("n_parse_retries", "sum"),
            llm_calls=("n_llm_calls", "sum"),
            saturated_steps=("saturated_steps", "sum"),
            truncations=("truncations", "sum"),
            wait_actions=("wait_count", "sum"),
            reset_actions=("reset_count", "sum"),
            crashes=("crash_reason", lambda s: int((s != "").sum())),
            reasoning_chars_total=("reasoning_chars", "sum"),
        )
    )
    lrm_summary["reasoning_chars_per_step"] = lrm_summary["reasoning_chars_total"] / lrm_summary["total_steps_sum"]
    lrm_summary["wait_pct"] = 100.0 * lrm_summary["wait_actions"] / lrm_summary["total_steps_sum"]
    lrm_summary.to_csv(OUT_DIR / "inv4_lrm_summary.csv", index=False)
    print("\nLRM Copied-Reasoning/Elaborate Run Metadata Summary:")
    print(lrm_summary.round(2).to_string(index=False))

    # Check action-only reasoning tokens (why did V4-Pro action-only have reasoning_tokens?)
    ao_summary = ao_runs.groupby("short_model", as_index=False).agg(
        runs=("file", "count"),
        steps=("total_steps", "sum"),
        out_tok_M=("total_output_tokens", lambda s: s.sum() / 1e6),
        reas_tok_M=("total_reasoning_tokens", lambda s: s.sum() / 1e6),
        cost_usd=("total_cost", "sum"),
    )
    ao_summary.to_csv(OUT_DIR / "inv4_lrm_action_only_summary.csv", index=False)
    print("\nLRM Action-Only/Elaborate Summary:")
    print(ao_summary.round(3).to_string(index=False))

    print("\n=== 2. Streaming 192 Human replays ===", flush=True)
    h_plays, h_lvls = scan_human_replays(raw_df)
    h_plays.to_csv(OUT_DIR / "inv4_human_plays.csv", index=False)
    h_lvls.to_csv(OUT_DIR / "inv4_human_level_discovery.csv", index=False)
    print(f"Human plays (non-practice, L0-8): {len(h_plays)}, level discovery rows: {len(h_lvls)}, PC observed: {int(h_lvls.observed_pc.sum())} (peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MB)")
    h_lvl_tot = h_plays.groupby(["subject", "game", "cohort", "level"])["dur_s"].sum()
    print("Human level total duration (s) median/IQR:", np.median(h_lvl_tot), np.percentile(h_lvl_tot, [25, 75]))
    print("Human frames/keydown median/IQR (plays with keydowns>0):",
          np.median(h_plays[h_plays.keydowns > 0]["frames"] / h_plays[h_plays.keydowns > 0]["keydowns"]),
          np.percentile(h_plays[h_plays.keydowns > 0]["frames"] / h_plays[h_plays.keydowns > 0]["keydowns"], [25, 75]))

    print("\n=== 3. Computing Budget-Sensitivity Discovery EMDs ===", flush=True)
    ep_obs = compute_episode_count_discovery(raw_df)
    cum_df = compute_cumulative_run_discovery(raw_df)

    lrm_cr_obs = lrm_lvls[
        (lrm_lvls.rationale_mode == "copied-reasoning")
        & (lrm_lvls.suggestion_level == "elaborate")
        & (lrm_lvls.observed_pc)
    ]
    h_obs = h_lvls[h_lvls.observed_pc]

    surv_pc = P.derive_survival(raw_df, include_ez_curriculum=True, censor_after_failure=True, consecutive_wins_required=2)
    surv_obs = surv_pc[surv_pc.observed == 1]

    agents = [
        ("DDQN", "DDQN", False),
        ("EfficientZero", "EfficientZero", False),
        ("EMPA", "EMPA", False),
    ] + [(LRM_SHORT[m], m, True) for m in LRM_MODELS]

    h_pc = surv_obs[surv_obs.model == "Human"]["discovery_steps"].astype(float).values
    h_frames = h_obs["disc_frames"].astype(float).values
    h_frames_div4 = h_frames / 4.0
    h_keydowns = h_obs["disc_keydowns"].astype(float).values
    h_eps = ep_obs[ep_obs.model == "Human"]["disc_episodes"].astype(float).values
    h_wall_s = h_obs["disc_wall_s"].astype(float).values
    h_game_s = h_frames * 0.05
    h_cum_run = cum_df[cum_df.model == "Human"]["cum_run_steps"].astype(float).values

    rows = []
    for label, model_key, is_llm in agents:
        if is_llm:
            s_pc = surv_obs[(surv_obs.model == model_key) & (surv_obs.rationale_mode == "copied-reasoning") & (surv_obs.suggestion_level == "elaborate")]["discovery_steps"].astype(float).values
            s_ep = ep_obs[(ep_obs.model == model_key) & (ep_obs.rationale_mode == "copied-reasoning") & (ep_obs.suggestion_level == "elaborate")]["disc_episodes"].astype(float).values
            s_cum = cum_df[cum_df.model == model_key]["cum_run_steps"].astype(float).values
            sub_l = lrm_cr_obs[lrm_cr_obs.model == model_key]
            a_frames = sub_l["disc_frames"].astype(float).values
            a_dec = sub_l["disc_decisions"].astype(float).values
            a_nonwait = sub_l["disc_nonwait"].astype(float).values
            a_wall_s = sub_l["disc_wall_s"].astype(float).values
            a_game_s = sub_l["disc_game_s"].astype(float).values
            med_out_tok = float(np.median(sub_l["disc_output_tokens"])) if len(sub_l) else np.nan
            med_reas_tok = float(np.median(sub_l["disc_reasoning_tokens"])) if len(sub_l) else np.nan
            med_cost = float(np.median(sub_l["disc_cost"])) if len(sub_l) else np.nan
        else:
            s_pc = surv_obs[surv_obs.model == model_key]["discovery_steps"].astype(float).values
            s_ep = ep_obs[ep_obs.model == model_key]["disc_episodes"].astype(float).values
            s_cum = cum_df[cum_df.model == model_key]["cum_run_steps"].astype(float).values
            a_frames = s_pc
            a_dec = s_pc / 4.0
            a_nonwait = np.array([])
            a_wall_s = np.array([])
            a_game_s = s_pc * 0.05
            med_out_tok = med_reas_tok = med_cost = np.nan

        rows.append({
            "agent": label,
            "is_lrm": is_llm,
            "n_disc": len(s_pc),
            "EMD_PC_native": emd_log1p(h_pc, s_pc),
            "EMD_engine_frames": emd_log1p(h_frames, a_frames),
            "EMD_4frame_equiv": emd_log1p(h_frames_div4, a_dec),
            "EMD_keydown_vs_nonwait": emd_log1p(h_keydowns, a_nonwait) if len(a_nonwait) else np.nan,
            "EMD_episodes_to_win": emd_log1p(h_eps, s_ep),
            "EMD_game_seconds_20Hz": emd_log1p(h_game_s, a_game_s),
            "EMD_real_wall_seconds": emd_log1p(h_wall_s, a_wall_s) if len(a_wall_s) else np.nan,
            "EMD_cum_run_steps": emd_log1p(h_cum_run, s_cum),
            "med_native_steps": float(np.median(s_pc)),
            "med_frames": float(np.median(a_frames)),
            "med_episodes": float(np.median(s_ep)),
            "med_wall_s": float(np.median(a_wall_s)) if len(a_wall_s) else np.nan,
            "med_out_tokens": med_out_tok,
            "med_reas_tokens": med_reas_tok,
            "med_cost_usd": med_cost,
        })

    budget_df = pd.DataFrame(rows)
    budget_df.to_csv(OUT_DIR / "inv4_budget_sensitivity.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print("\nDiscovery EMD & Medians Across Budget Definitions:")
    print(budget_df.round(3).to_string(index=False))

    lrm_sub = budget_df[budget_df.is_lrm].copy()
    cols_to_rank = [
        "EMD_PC_native", "EMD_engine_frames", "EMD_4frame_equiv",
        "EMD_keydown_vs_nonwait", "EMD_episodes_to_win",
        "EMD_real_wall_seconds", "EMD_cum_run_steps",
    ]
    print("\nLRM Rankings (1=closest to human) and Kendall tau vs PC_native:")
    rank_tbl = pd.DataFrame({"agent": lrm_sub["agent"]})
    base_ranks = lrm_sub["EMD_PC_native"].rank()
    for c in cols_to_rank:
        r = lrm_sub[c].rank()
        rank_tbl[c.replace("EMD_", "R_")] = r.astype(int)
        tau, p = kendalltau(base_ranks, r)
        print(f"  {c:26s}: tau vs PC = {tau:+.3f} (p={p:.3f}), top1 = {lrm_sub.loc[lrm_sub[c].idxmin(), 'agent']}")
    rank_tbl.to_csv(OUT_DIR / "inv4_lrm_ranks.csv", index=False)
    print(rank_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
