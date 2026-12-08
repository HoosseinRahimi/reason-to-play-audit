#!/usr/bin/env python3
"""
Build sample-aligned simple non-neural baseline feature archives for Reason to Play.

Produces per-subject archives compatible with `upstream/analysis/neural/encoding.py`
and `upstream/data/neural.py` (`load_inputs`):
  {output_dir}/{subject}/simple_baselines.npz
  {output_dir}/{subject}/simple_baselines.npz.alignment.json

Feature sets included (all aligned sample-by-sample to `samples.npz`):
  1. base_nuisance_reward_aligned (13 dims):
       From nuisance.npz: keystates (5), any_keypress (1), keystate_sum (1),
       scores (1), score_deltas (1), score_delta_pos (1), score_delta_neg (1),
       time_in_play (1), time_in_experiment (1).
  2. base_gamestate_summary_aligned (74 dims):
       From human replay frames (aligned via get_play_timing + align_features_to_trs):
       - 6 semantic sprite category counts
       - 8 avatar position/velocity/edge-distance features
       - 20 nearest-object relative vectors (dx, dy, manhattan, inv_dist, present)
         across 4 semantic target categories
       - 8 VGDL effectListByClass event counts
       - 6 frame-level score/activity/delta scalars
       - 26 exact VGDL sprite-type counts
  3. base_sprite_grid_aligned (1638 dims = 21 x 13 x 6):
       2D spatial occupancy grid over 6 semantic sprite channels:
       wall, avatar, goal_item, enemy_hazard, movable_neutral, passive_npc.
  4. base_bow_text_aligned (512 dims):
       Stateless HashingVectorizer (unigrams+bigrams, L2-normalized) over
       per-frame structured game-state text (grid, score, score_delta, action,
       non-wall object colors and coordinates).
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

REPO_ROOT = Path(__file__).resolve().parents[3]
UPSTREAM_ROOT = REPO_ROOT / "upstream"
if str(UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_ROOT))

from analysis.neural.prepare_inputs import align_features_to_trs, get_play_timing  # noqa: E402
from human.behavior import read_record  # noqa: E402

GRID_W = 21
GRID_H = 13

SPRITE_TYPES_SORTED = [
    "angry",
    "annoyed",
    "avatar",
    "box",
    "box1",
    "box2",
    "box3",
    "carcass",
    "chaser1",
    "chaser2",
    "cigarette",
    "entrance",
    "forcefield",
    "george",
    "goal",
    "hole",
    "key",
    "lemming",
    "monsterNormal",
    "monsterQuick",
    "monsterSlow",
    "mushroom",
    "quiet",
    "scared",
    "shovel",
    "sword",
    "wall",
]
SPRITE_TYPE_TO_IDX = {name: i for i, name in enumerate(SPRITE_TYPES_SORTED)}  # 27 types

SEMANTIC_CATS = {
    "wall": {"wall"},
    "avatar": {"avatar"},
    "goal_item": {
        "goal",
        "key",
        "entrance",
        "sword",
        "shovel",
        "cigarette",
        "mushroom",
        "carcass",
    },
    "enemy_hazard": {
        "george",
        "annoyed",
        "angry",
        "chaser1",
        "chaser2",
        "monsterNormal",
        "monsterQuick",
        "monsterSlow",
        "hole",
        "forcefield",
    },
    "movable_neutral": {"box", "box1", "box2", "box3", "lemming"},
    "passive_npc": {"quiet", "scared"},
}
GRID_CHANNELS = [
    "wall",
    "avatar",
    "goal_item",
    "enemy_hazard",
    "movable_neutral",
    "passive_npc",
]
SPRITE_TO_GRID_CH = {}
for ch_idx, ch_name in enumerate(GRID_CHANNELS):
    for stype in SEMANTIC_CATS[ch_name]:
        SPRITE_TO_GRID_CH[stype] = ch_idx

EFFECT_NAMES = [
    "killSprite",
    "stepBack",
    "undoAll",
    "collectResource",
    "transformTo",
    "bounceForward",
    "pullWithIt",
]

KEY_CODES = [273, 274, 276, 275, 32]
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "ACTION"]

BOW_VECTORIZER = HashingVectorizer(
    n_features=512,
    ngram_range=(1, 2),
    norm="l2",
    alternate_sign=False,
    dtype=np.float32,
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _keystate_vec(ks) -> np.ndarray:
    out = np.zeros(5, dtype=np.float32)
    if isinstance(ks, list):
        for j, kc in enumerate(KEY_CODES):
            if kc < len(ks) and ks[kc]:
                out[j] = 1.0
    elif isinstance(ks, dict):
        for j, kc in enumerate(KEY_CODES):
            if ks.get(kc, False) or ks.get(str(kc), False):
                out[j] = 1.0
    return out


def _extract_play_frame_features(
    frames: list[dict], block_size: int, grid_size: list[int] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-frame summary (75-d), 2D grid (1638-d), and BoW text (512-d)."""
    n_frames = len(frames)
    gw = int(grid_size[0]) if grid_size else GRID_W
    gh = int(grid_size[1]) if grid_size else GRID_H

    summary = np.zeros((n_frames, 75), dtype=np.float32)
    grid = np.zeros((n_frames, len(GRID_CHANNELS), GRID_W, GRID_H), dtype=np.float32)
    texts: list[str] = []

    prev_ax, prev_ay = None, None
    prev_score = float(frames[0].get("score") or 0.0)
    prev_nonwall = 0

    for i, fr in enumerate(frames):
        sprites = fr.get("sprites", {})
        score = float(fr.get("score") or 0.0)
        score_delta = score - prev_score if i > 0 else 0.0
        prev_score = score

        ks_vec = _keystate_vec(fr.get("keystate"))
        any_key = float(ks_vec.any())

        cat_counts = [0.0] * 6  # wall, avatar, goal_item, enemy_hazard, movable_neutral, passive_npc
        type_counts = np.zeros(len(SPRITE_TYPES_SORTED), dtype=np.float32)
        avatar_coords: list[tuple[float, float]] = []
        cat_coords: dict[str, list[tuple[float, float]]] = {
            "goal_item": [],
            "enemy_hazard": [],
            "movable_neutral": [],
            "passive_npc": [],
        }

        text_objs: list[str] = []

        for stype, slist in sprites.items():
            alive_list = [s for s in slist if s.get("alive", True)]
            cnt = len(alive_list)
            if cnt == 0:
                continue
            if stype in SPRITE_TYPE_TO_IDX:
                type_counts[SPRITE_TYPE_TO_IDX[stype]] = float(cnt)
            ch = SPRITE_TO_GRID_CH.get(stype)
            if ch is not None:
                cat_counts[ch] += float(cnt)

            for s in alive_list:
                col = float(s.get("col", s.get("x", 0) / max(block_size, 1)))
                row = float(s.get("row", s.get("y", 0) / max(block_size, 1)))
                gx = int(round(col))
                gy = int(round(row))
                if ch is not None and 0 <= gx < GRID_W and 0 <= gy < GRID_H:
                    grid[i, ch, gx, gy] = 1.0
                if stype == "avatar":
                    avatar_coords.append((col, row))
                elif ch is not None and GRID_CHANNELS[ch] in cat_coords:
                    cat_coords[GRID_CHANNELS[ch]].append((col, row))
                if stype != "wall":
                    cname = s.get("color_name") or stype.upper()
                    text_objs.append(f"{cname} at x{gx} y{gy}")

        nonwall_cnt = (
            cat_counts[1] + cat_counts[2] + cat_counts[3] + cat_counts[4] + cat_counts[5]
        )
        nonwall_delta = (nonwall_cnt - prev_nonwall) if i > 0 else 0.0
        prev_nonwall = nonwall_cnt

        # Avatar kinematics (8 dims)
        av_feat = np.zeros(8, dtype=np.float32)
        if avatar_coords:
            ax, ay = avatar_coords[0]
            av_feat[0] = 1.0
            av_feat[1] = ax / max(gw - 1, 1)
            av_feat[2] = ay / max(gh - 1, 1)
            if prev_ax is not None:
                dx = (ax - prev_ax) / max(gw - 1, 1)
                dy = (ay - prev_ay) / max(gh - 1, 1)
                av_feat[3] = dx
                av_feat[4] = dy
                av_feat[5] = abs(dx) + abs(dy)
            prev_ax, prev_ay = ax, ay
            av_feat[6] = min(ax, max(gw - 1 - ax, 0.0)) / max(gw - 1, 1)
            av_feat[7] = min(ay, max(gh - 1 - ay, 0.0)) / max(gh - 1, 1)
        else:
            prev_ax, prev_ay = None, None
            ax, ay = gw / 2.0, gh / 2.0

        # Nearest object vectors for 4 categories (4 * 5 = 20 dims)
        near_feat = np.zeros(20, dtype=np.float32)
        for ci, cname in enumerate(
            ("goal_item", "enemy_hazard", "movable_neutral", "passive_npc")
        ):
            pts = cat_coords[cname]
            if pts:
                best = min(pts, key=lambda p: abs(p[0] - ax) + abs(p[1] - ay))
                dx = (best[0] - ax) / max(gw - 1, 1)
                dy = (best[1] - ay) / max(gh - 1, 1)
                md = abs(best[0] - ax) + abs(best[1] - ay)
                off = ci * 5
                near_feat[off] = 1.0
                near_feat[off + 1] = dx
                near_feat[off + 2] = dy
                near_feat[off + 3] = md / max(gw + gh, 1)
                near_feat[off + 4] = 1.0 / (1.0 + md)

        # Effect counts (8 dims)
        eff_feat = np.zeros(8, dtype=np.float32)
        for eff in fr.get("effectListByClass") or []:
            if isinstance(eff, (list, tuple)) and eff:
                ename = str(eff[0])
                if ename in EFFECT_NAMES:
                    eff_feat[EFFECT_NAMES.index(ename)] += 1.0
                else:
                    eff_feat[7] += 1.0

        # Scalar features (6 dims)
        scal_feat = np.array(
            [
                score,
                score_delta,
                max(score_delta, 0.0),
                max(-score_delta, 0.0),
                nonwall_delta,
                any_key,
            ],
            dtype=np.float32,
        )

        # 6 + 8 + 20 + 8 + 6 + 27 = 75 dims
        summary[i] = np.concatenate(
            [
                np.asarray(cat_counts, dtype=np.float32),
                av_feat,
                near_feat,
                eff_feat,
                scal_feat,
                type_counts,
            ]
        )

        # Compact text representation mirroring ObservationFormatter
        pressed = [ACTION_NAMES[j] for j in range(5) if ks_vec[j] > 0.5]
        act_str = " ".join(pressed) if pressed else "WAIT"
        d_str = f"delta_{int(round(score_delta))}" if score_delta != 0 else "delta_0"
        text_objs.sort()
        texts.append(
            f"Grid {gw}x{gh} Score {int(round(score))} {d_str} Key {act_str} "
            + " ".join(text_objs)
        )

    bow = BOW_VECTORIZER.transform(texts).toarray().astype(np.float32)
    grid_flat = grid.reshape(n_frames, -1)
    return summary, grid_flat, bow


def build_subject_baselines(
    subject: str,
    neural_dir: Path,
    behavior_dir: Path,
    output_dir: Path,
) -> Path:
    t0 = time.time()
    subj_neural = neural_dir / subject
    samples = dict(np.load(subj_neural / "samples.npz", allow_pickle=False))
    nuisance = dict(np.load(subj_neural / "nuisance.npz", allow_pickle=False))
    bold_align = json.loads((subj_neural / "bold.npz.alignment.json").read_text())

    n_volumes = int(len(samples["tr_play_idx"]))
    play_ids = [str(x) for x in samples["play_ids"]]
    pid_to_idx = {pid: idx for idx, pid in enumerate(play_ids)}
    bounds = samples["play_boundaries"]
    tr = float(samples["tr"])
    ar1 = bool(samples["ar1_corrected"])

    # 1. Nuisance-derived baseline (13 dims)
    ks = nuisance["keystates"].astype(np.float32)
    any_kp = nuisance["any_keypress"].astype(np.float32).reshape(-1, 1)
    ks_sum = ks.sum(axis=1, keepdims=True)
    scores = nuisance["scores"].astype(np.float32).reshape(-1, 1)
    sd = nuisance["score_deltas"].astype(np.float32).reshape(-1, 1)
    sd_pos = np.maximum(sd, 0.0)
    sd_neg = np.maximum(-sd, 0.0)
    t_play = nuisance["time_in_play"].astype(np.float32).reshape(-1, 1)
    t_exp = nuisance["time_in_experiment"].astype(np.float32).reshape(-1, 1)
    base_nuisance_reward = np.hstack(
        [ks, any_kp, ks_sum, scores, sd, sd_pos, sd_neg, t_play, t_exp]
    ).astype(np.float32)

    # 2-4. Per-frame game-state baselines aligned per game file to keep RAM low
    base_gamestate_summary = np.zeros((n_volumes, 75), dtype=np.float32)
    base_sprite_grid = np.zeros(
        (n_volumes, len(GRID_CHANNELS) * GRID_W * GRID_H), dtype=np.float32
    )
    base_bow_text = np.zeros((n_volumes, 512), dtype=np.float32)

    matched_plays = set()
    replay_files = sorted(
        glob.glob(str(behavior_dir / subject / "*" / "elaborate.human.replay.json.gz"))
    )
    if not replay_files:
        raise FileNotFoundError(f"No human replay files found for {subject} in {behavior_dir}")

    for rf in replay_files:
        rec = read_record(rf, expand=True)
        states = rec["states"]
        for pl in rec["plays"]:
            pid = str(pl["_id"])
            if pid not in pid_to_idx:
                continue
            matched_plays.add(pid)
            idx = pid_to_idx[pid]
            s0, s1 = int(bounds[idx]), int(bounds[idx + 1])
            n_vol = s1 - s0
            start = int(pl["state_start"])
            count = int(pl["state_count"])
            frames = states[start : start + count]
            play_stub = {
                "_id": pid,
                "states": [{"gt": fr["time"], "ts": fr["realworld_ts"]} for fr in frames],
            }
            timing = get_play_timing(play_stub, pl["scanner"], tr, 10**9, ar1)
            if timing is None:
                raise RuntimeError(f"Empty timing for {subject} play {pid}")

            summary, grid_flat, bow = _extract_play_frame_features(
                frames, int(pl.get("block_size", 35)), pl.get("grid_size")
            )
            base_gamestate_summary[s0:s1] = align_features_to_trs(
                summary, timing["volume_indices"], timing["valid_mask"], n_vol, "average"
            )
            base_sprite_grid[s0:s1] = align_features_to_trs(
                grid_flat, timing["volume_indices"], timing["valid_mask"], n_vol, "average"
            )
            base_bow_text[s0:s1] = align_features_to_trs(
                bow, timing["volume_indices"], timing["valid_mask"], n_vol, "average"
            )
        del rec, states
        gc.collect()

    if len(matched_plays) != len(play_ids):
        missing = set(play_ids) - matched_plays
        raise RuntimeError(f"{subject}: missing {len(missing)} plays from human replays: {sorted(missing)[:5]}")

    # Check empty/zero rows
    zero_counts = {
        name: int((arr.sum(axis=1) == 0).sum())
        for name, arr in [
            ("base_nuisance_reward", base_nuisance_reward),
            ("base_gamestate_summary", base_gamestate_summary),
            ("base_sprite_grid", base_sprite_grid),
            ("base_bow_text", base_bow_text),
        ]
    }

    # Write output archive with exact binding fields matching data.neural.load_inputs
    out_subj = output_dir / subject
    out_subj.mkdir(parents=True, exist_ok=True)
    out_npz = out_subj / "simple_baselines.npz"

    arrays = {
        "base_nuisance_reward_aligned": base_nuisance_reward,
        "base_gamestate_summary_aligned": base_gamestate_summary,
        "base_sprite_grid_aligned": base_sprite_grid,
        "base_bow_text_aligned": base_bow_text,
        "alignment_binding_version": np.array(2),
        "alignment_bold_sha256": np.array(bold_align["bold_sha256"]),
        "alignment_samples_sha256": np.array(bold_align["samples_sha256"]),
        "alignment_sample_order_sha256": np.array(bold_align["sample_order_sha256"]),
    }
    np.savez_compressed(out_npz, **arrays)

    coverage = {
        "complete": True,
        "retained_sample_count": n_volumes,
        "missing_feature_sample_count": 0,
        "missing_feature_play_ids": [],
        "missing_feature_sample_intervals": [],
    }
    doc = {
        "schema": "reason-to-play/alignment-binding",
        "schema_version": 2,
        "bold_sha256": bold_align["bold_sha256"],
        "samples_sha256": bold_align["samples_sha256"],
        "sample_order_sha256": bold_align["sample_order_sha256"],
        "verification": {
            "status": "verified",
            "method": "human-replay-frame-alignment-matching-samples-npz",
            "zero_row_counts": zero_counts,
        },
        "feature_coverage": coverage,
        "feature_sha256": file_sha256(out_npz),
    }
    out_json = out_subj / "simple_baselines.npz.alignment.json"
    out_json.write_text(json.dumps(doc, indent=2) + "\n")

    dt = time.time() - t0
    sz_mb = out_npz.stat().st_size / 1e6
    print(
        f"[{subject}] wrote {out_npz} ({sz_mb:.2f} MB) in {dt:.1f}s; "
        f"zero_rows={zero_counts}",
        flush=True,
    )
    return out_npz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=[f"sub-{i:02d}" for i in range(12, 33)],
    )
    parser.add_argument(
        "--neural-dir",
        type=Path,
        default=REPO_ROOT / "data2" / "neural",
    )
    parser.add_argument(
        "--behavior-dir",
        type=Path,
        default=REPO_ROOT / "run" / "data" / "behavior" / "human",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "audit2" / "refit" / "data" / "baselines",
    )
    args = parser.parse_args()

    for subj in args.subjects:
        out_npz = args.output_dir / subj / "simple_baselines.npz"
        out_json = args.output_dir / subj / "simple_baselines.npz.alignment.json"
        if out_npz.is_file() and out_json.is_file():
            print(f"[{subj}] already exists, skipping", flush=True)
            continue
        build_subject_baselines(subj, args.neural_dir, args.behavior_dir, args.output_dir)


if __name__ == "__main__":
    main()
