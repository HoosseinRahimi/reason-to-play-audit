#!/usr/bin/env python3
"""
Modal GPU runner for Reason to Play neural encoding refits.

App prefix: rtp-refit-
No persistent Volumes: each subject container downloads its own required files
from csbotos/reason-to-play at the pinned revision into container /tmp disk,
fits all requested layers via upstream `analysis.neural.encoding.run_encoding_model`,
aggregates ROI correlations using the released AAL atlas + common-mask.npz
(`analysis.neural.roi`), and returns lightweight ROI CSV rows + timing logs.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import modal

UPSTREAM_REV = "d94b686666c34743356fef2b13b4b9c57f3ab994"
DATASET_REPO = "csbotos/reason-to-play"
DATASET_REV = "0c674c3ff19b64a55f3fba6d862f5fb828292b74"

_parents = Path(__file__).resolve().parents
REPO_ROOT = _parents[3] if len(_parents) > 3 else _parents[-1]
REFIT_DIR = REPO_ROOT / "audit2" / "refit"

app = modal.App("rtp-refit-encoding")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch",
        "numpy==2.5.5",
        "scipy==1.18.1",
        "scikit-learn==1.9.1",
        "pandas==3.1.2",
        "nibabel==5.5.0",
        "nilearn==0.14.1",
        "himalaya==0.4.11",
        "huggingface-hub==1.33.0",
        "hf-xet==1.8.0",
        "tqdm==4.70.1",
    )
    .pip_install(
        f"reason-to-play[analysis,download] @ git+https://github.com/botcs/reason-to-play-src.git@{UPSTREAM_REV}"
    )
)


def make_pilot_jobs() -> list[dict]:
    jobs = []
    for lidx in (1, 11, 16, 27):
        jobs.append(
            {
                "model": "qwen35_9b",
                "variant": "all",
                "stream": "main",
                "family": "Qwen3.5",
                "backbone": "Qwen",
                "n_layers": 32,
                "layer_idx": lidx,
                "layer": f"llm_qwen35_9b__all__main_layer_{lidx}",
                "feature_relpath": "model-features/lrm/qwen3.5-9b/elaborate--all--main.npz",
            }
        )
    ez_hooks = [
        (3, "ez_representation_resblocks_0"),
        (5, "ez_value_policy_fc_values_0_0"),
        (8, "ez_value_policy_fc_policy_0"),
    ]
    for lidx, hook in ez_hooks:
        jobs.append(
            {
                "model": "ez",
                "variant": "",
                "stream": "",
                "family": "EfficientZero",
                "backbone": "EfficientZero",
                "n_layers": 15,
                "layer_idx": lidx,
                "layer": hook,
                "feature_relpath": "model-features/efficientzero.npz",
            }
        )
    for lidx, lname in [(0, "conv1"), (1, "conv2"), (2, "fc1")]:
        jobs.append(
            {
                "model": "ddqn",
                "variant": "",
                "stream": "",
                "family": "DDQN",
                "backbone": "DDQN",
                "n_layers": 4,
                "layer_idx": lidx,
                "layer": lname,
                "feature_relpath": "model-features/ddqn.npz",
            }
        )
    jobs.append(
        {
            "model": "hrr",
            "variant": "",
            "stream": "",
            "family": "EMPA-HRR",
            "backbone": "HRR",
            "n_layers": 1,
            "layer_idx": 0,
            "layer": "hrr",
            "feature_relpath": "model-features/empa/hrr.npz",
        }
    )
    for bname in (
        "base_nuisance_reward",
        "base_gamestate_summary",
        "base_sprite_grid",
        "base_bow_text",
    ):
        jobs.append(
            {
                "model": bname,
                "variant": "baseline",
                "stream": "main",
                "family": "SimpleBaseline",
                "backbone": "NonNeural",
                "n_layers": 1,
                "layer_idx": 0,
                "layer": bname,
                "feature_relpath": "model-features/simple_baselines.npz",
            }
        )
    return jobs


def make_full_jobs(qwen_layers: list[int] | None = None) -> list[dict]:
    if qwen_layers is None:
        qwen_layers = list(range(1, 33))
    jobs = []
    for lidx in qwen_layers:
        jobs.append(
            {
                "model": "qwen35_9b",
                "variant": "all",
                "stream": "main",
                "family": "Qwen3.5",
                "backbone": "Qwen",
                "n_layers": 32,
                "layer_idx": lidx,
                "layer": f"llm_qwen35_9b__all__main_layer_{lidx}",
                "feature_relpath": "model-features/lrm/qwen3.5-9b/elaborate--all--main.npz",
            }
        )
    ez_all_hooks = [
        (0, "ez_representation_downsample_net_resblocks1_0"),
        (1, "ez_representation_downsample_net_resblocks2_0"),
        (2, "ez_representation_downsample_net_resblocks3_0"),
        (3, "ez_representation_resblocks_0"),
        (4, "ez_value_policy_resblocks_0"),
        (5, "ez_value_policy_fc_values_0_0"),
        (6, "ez_value_policy_fc_values_0_1"),
        (7, "ez_value_policy_fc_values_0_3"),
        (8, "ez_value_policy_fc_policy_0"),
        (9, "ez_value_policy_fc_policy_1"),
        (10, "ez_value_policy_fc_policy_3"),
    ]
    for lidx, hook in ez_all_hooks:
        jobs.append(
            {
                "model": "ez",
                "variant": "",
                "stream": "",
                "family": "EfficientZero",
                "backbone": "EfficientZero",
                "n_layers": 15,
                "layer_idx": lidx,
                "layer": hook,
                "feature_relpath": "model-features/efficientzero.npz",
            }
        )
    for lidx, lname in [(0, "conv1"), (1, "conv2"), (2, "fc1"), (3, "q_values")]:
        jobs.append(
            {
                "model": "ddqn",
                "variant": "",
                "stream": "",
                "family": "DDQN",
                "backbone": "DDQN",
                "n_layers": 4,
                "layer_idx": lidx,
                "layer": lname,
                "feature_relpath": "model-features/ddqn.npz",
            }
        )
    jobs.append(
        {
            "model": "hrr",
            "variant": "",
            "stream": "",
            "family": "EMPA-HRR",
            "backbone": "HRR",
            "n_layers": 1,
            "layer_idx": 0,
            "layer": "hrr",
            "feature_relpath": "model-features/empa/hrr.npz",
        }
    )
    for bname in (
        "base_nuisance_reward",
        "base_gamestate_summary",
        "base_sprite_grid",
        "base_bow_text",
    ):
        jobs.append(
            {
                "model": bname,
                "variant": "baseline",
                "stream": "main",
                "family": "SimpleBaseline",
                "backbone": "NonNeural",
                "n_layers": 1,
                "layer_idx": 0,
                "layer": bname,
                "feature_relpath": "model-features/simple_baselines.npz",
            }
        )
    return jobs


@app.function(
    image=image,
    gpu="A10G",
    cpu=2.0,
    memory=8192,
    timeout=1500,
    max_containers=10,
)
def fit_subject(
    subject: str,
    jobs: list[dict],
    baseline_npz_bytes: bytes | None = None,
    baseline_json_bytes: bytes | None = None,
    seed: int = 23,
    max_level: int = 8,
    include_nuisance_bands: bool = True,
    n_iter: int = 100,
    backend: str = "torch_cuda",
) -> dict:
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    from analysis.neural.encoding import run_encoding_model
    from analysis.neural.roi import (
        build_common_mask_and_indexing,
        build_lateralized_roi_codes,
        precompute_roi_voxel_masks,
    )

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    t_start = time.time()
    print(
        f"[{subject}] Starting on GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}, "
        f"n_jobs={len(jobs)}, seed={seed}, backend={backend}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix=f"rtp_{subject}_") as tmpdir:
        tmp = Path(tmpdir)
        data_dir = tmp / "dataset"
        out_dir = tmp / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Determine unique HF patterns needed for this subject
        rel_files = sorted(
            {
                j["feature_relpath"]
                for j in jobs
                if j["feature_relpath"] != "model-features/simple_baselines.npz"
            }
        )
        allow_patterns = [
            "neural/atlas/aal-spm12/ROI_MNI_V4.nii",
            "neural/atlas/aal-spm12/ROI_MNI_V4.txt",
            "neural/atlas/common-mask.npz",
            f"neural/{subject}/bold.npz",
            f"neural/{subject}/bold.npz.alignment.json",
            f"neural/{subject}/samples.npz",
            f"neural/{subject}/nuisance.npz",
            f"neural/{subject}/nuisance.npz.alignment.json",
        ]
        for rf in rel_files:
            allow_patterns.append(f"neural/{subject}/{rf}")
            allow_patterns.append(f"neural/{subject}/{rf}.alignment.json")

        t_dl0 = time.time()
        snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REV,
            allow_patterns=allow_patterns,
            local_dir=str(data_dir),
        )
        t_dl = time.time() - t_dl0
        print(f"[{subject}] HF download finished in {t_dl:.1f}s", flush=True)

        subj_dir = data_dir / "neural" / subject
        if baseline_npz_bytes is not None and baseline_json_bytes is not None:
            bpath = subj_dir / "model-features" / "simple_baselines.npz"
            bpath.parent.mkdir(parents=True, exist_ok=True)
            bpath.write_bytes(baseline_npz_bytes)
            Path(str(bpath) + ".alignment.json").write_bytes(baseline_json_bytes)

        # Precompute ROI masks using the released atlas & common-mask
        atlas_nii = data_dir / "neural" / "atlas" / "aal-spm12" / "ROI_MNI_V4.nii"
        atlas_txt = data_dir / "neural" / "atlas" / "aal-spm12" / "ROI_MNI_V4.txt"
        common_mask_path = data_dir / "neural" / "atlas" / "common-mask.npz"
        roi_lat = build_lateralized_roi_codes(atlas_txt)

        # Read subject mask once from bold.npz
        with np.load(subj_dir / "bold.npz", allow_pickle=False) as bd:
            subj_mask = np.asarray(bd["mask"], dtype=bool)
            subj_affine = np.asarray(bd["mask_affine"])
        subject_masks = {subject: (subj_mask, subj_affine, int(subj_mask.sum()))}
        common_mask, common_affine, common_to_subj = build_common_mask_and_indexing(
            subject_masks, common_mask_path=common_mask_path
        )
        c2s = common_to_subj[subject]
        roi_voxel_masks = precompute_roi_voxel_masks(
            common_mask, common_affine, str(atlas_nii), roi_lat
        )

        roi_rows = []
        job_logs = []

        for idx, job in enumerate(jobs):
            t_j0 = time.time()
            feat_path = subj_dir / job["feature_relpath"]
            layer = job["layer"]
            res = run_encoding_model(
                subject=subject,
                data_dir=data_dir,
                output_dir=out_dir,
                layer=layer,
                max_level=max_level,
                include_nuisance_bands=include_nuisance_bands,
                backend=backend,
                seed=seed,
                feature_file=feat_path,
            )
            dt_j = time.time() - t_j0

            suffix = "_with_nuisance" if include_nuisance_bands else ""
            res_npz = out_dir / subject / f"encoding_results_{layer}{suffix}.npz"
            with np.load(res_npz, allow_pickle=False) as d:
                partitions = np.asarray(d["partition_ids"])
                n_partitions = len(partitions)
                n_valid_vols = int(d["n_valid_volumes"])
                n_vols = int(d["n_volumes"])
                n_feat_raw = int(d["n_features_main_raw"])
                actual_backend = str(d["actual_backend"].item())

                wb_means = {}
                for band in ("main", "full"):
                    perf_subj = np.asarray(d[f"performances_{band}"])
                    perf_common = perf_subj[c2s, :]
                    wb_means[band] = float(np.mean(perf_common))

                    n_layers = job["n_layers"]
                    layer_idx = job["layer_idx"]
                    layer_depth = (
                        round((layer_idx - 1) / (n_layers - 1), 4)
                        if n_layers > 1
                        else 0.0
                    )
                    if job["model"] in ("ez", "ddqn", "hrr"):
                        layer_depth = round(layer_idx / max(n_layers - 1, 1), 4)

                    for (roi_short, side), vox_mask in roi_voxel_masks.items():
                        n_vox = int(vox_mask.sum())
                        if n_vox == 0:
                            continue
                        for p_i in range(n_partitions):
                            val = float(np.mean(perf_common[vox_mask, p_i]))
                            roi_rows.append(
                                {
                                    "model": job["model"],
                                    "variant": job["variant"],
                                    "stream": job["stream"],
                                    "fit_condition": "with-nuisance"
                                    if include_nuisance_bands
                                    else "main-only",
                                    "family": job["family"],
                                    "backbone": job["backbone"],
                                    "n_layers": n_layers,
                                    "layer_idx": layer_idx,
                                    "layer_depth": layer_depth,
                                    "band": band,
                                    "ROI": roi_short,
                                    "side": side,
                                    "subject": subject,
                                    "partition": int(partitions[p_i]),
                                    "performance": val,
                                    "n_voxels": n_vox,
                                }
                            )

            # Remove result file immediately to keep disk low
            res_npz.unlink(missing_ok=True)
            del res
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            job_log = {
                "subject": subject,
                "job_idx": idx,
                "model": job["model"],
                "layer": layer,
                "layer_idx": job["layer_idx"],
                "wall_seconds": round(dt_j, 3),
                "actual_backend": actual_backend,
                "n_volumes": n_vols,
                "n_valid_volumes": n_valid_vols,
                "n_features_main_raw": n_feat_raw,
                "wb_mean_r_main": round(wb_means["main"], 6),
                "wb_mean_r_full": round(wb_means["full"], 6),
            }
            job_logs.append(job_log)
            print(
                f"[{subject}] ({idx+1}/{len(jobs)}) {job['model']} {layer}: "
                f"{dt_j:.2f}s, main={wb_means['main']:.5f}, full={wb_means['full']:.5f}",
                flush=True,
            )

    dt_total = time.time() - t_start
    return {
        "subject": subject,
        "download_seconds": round(t_dl, 2),
        "total_seconds": round(dt_total, 2),
        "n_jobs": len(jobs),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "job_logs": job_logs,
        "roi_rows": roi_rows,
    }


@app.function(
    image=image,
    gpu="A10G",
    cpu=2.0,
    memory=8192,
    timeout=1500,
    max_containers=10,
)
def fit_joint_subject(
    subject: str,
    baseline_npz_bytes: bytes,
    baseline_json_bytes: bytes,
    qwen_layer_idx: int = 16,
    baseline_key: str = "base_gamestate_summary",
    seed: int = 23,
    max_level: int = 8,
    n_iter: int = 100,
) -> dict:
    import gc
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from sklearn.decomposition import PCA
    from himalaya.backend import set_backend
    from himalaya.ridge import GroupRidgeCV
    from himalaya.scoring import correlation_score

    from data.neural import load_inputs, read_feature_binding
    from analysis.neural.encoding import (
        FEATURE_BUDGET_RATIO,
        LAGS,
        N_LAGS,
        PartitionCV,
        create_lagged_features,
        create_onehot,
        filter_to_max_level,
        zscore_by_train,
    )
    from analysis.neural.roi import (
        build_common_mask_and_indexing,
        build_lateralized_roi_codes,
        precompute_roi_voxel_masks,
    )

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    set_backend("torch_cuda")

    t_start = time.time()
    qwen_layer = f"llm_qwen35_9b__all__main_layer_{qwen_layer_idx}"
    qwen_rel = "model-features/lrm/qwen3.5-9b/elaborate--all--main.npz"

    with tempfile.TemporaryDirectory(prefix=f"rtp_joint_{subject}_") as tmpdir:
        tmp = Path(tmpdir)
        data_dir = tmp / "dataset"
        allow_patterns = [
            "neural/atlas/aal-spm12/ROI_MNI_V4.nii",
            "neural/atlas/aal-spm12/ROI_MNI_V4.txt",
            "neural/atlas/common-mask.npz",
            f"neural/{subject}/bold.npz",
            f"neural/{subject}/bold.npz.alignment.json",
            f"neural/{subject}/samples.npz",
            f"neural/{subject}/nuisance.npz",
            f"neural/{subject}/nuisance.npz.alignment.json",
            f"neural/{subject}/{qwen_rel}",
            f"neural/{subject}/{qwen_rel}.alignment.json",
        ]
        t_dl0 = time.time()
        snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REV,
            allow_patterns=allow_patterns,
            local_dir=str(data_dir),
        )
        t_dl = time.time() - t_dl0

        subj_dir = data_dir / "neural" / subject
        bpath = subj_dir / "model-features" / "simple_baselines.npz"
        bpath.parent.mkdir(parents=True, exist_ok=True)
        bpath.write_bytes(baseline_npz_bytes)
        Path(str(bpath) + ".alignment.json").write_bytes(baseline_json_bytes)
        read_feature_binding(bpath, subj_dir)

        data = load_inputs(subj_dir, subj_dir / qwen_rel, qwen_layer)
        with np.load(bpath, allow_pickle=False) as bsrc:
            data[f"{baseline_key}_aligned"] = bsrc[f"{baseline_key}_aligned"]

        data = filter_to_max_level(data, max_level)

        Y = data["voxel_ts"].T
        n_volumes, n_targets = Y.shape
        pb = data["play_boundaries"]

        X_qwen_raw = data[f"{qwen_layer}_aligned"]
        X_base_raw = data[f"{baseline_key}_aligned"]
        valid_mask = (X_qwen_raw.sum(axis=1) != 0) & (X_base_raw.sum(axis=1) != 0)

        n_games = int(data["n_games"])
        game_oh = create_onehot(data["tr_game_idx"], n_games)
        u_lv = np.unique(data["tr_level_idx"])
        lv_map = {lv: i for i, lv in enumerate(u_lv)}
        lv_oh = create_onehot(np.array([lv_map[lv] for lv in data["tr_level_idx"]]), len(u_lv))
        X_id_raw = np.hstack([game_oh, lv_oh])
        X_btn_raw = data["keystates"] if "keystates" in data else data["any_keypress"].reshape(-1, 1)
        X_time_raw = np.hstack(
            [data["time_in_play"].reshape(-1, 1), data["time_in_experiment"].reshape(-1, 1)]
        )

        raw_bands = {
            "qwen": X_qwen_raw,
            "gamestate": X_base_raw,
            "identity": X_id_raw,
            "button": X_btn_raw,
            "time": X_time_raw,
        }
        band_names = ["qwen", "gamestate", "identity", "button", "time"]
        tr_partition_idx = data["tr_level_idx"] // 3
        unique_partitions = sorted(np.unique(tr_partition_idx))
        n_folds = len(unique_partitions)

        perfs = {b: np.zeros((n_targets, n_folds), dtype=np.float32) for b in band_names}
        perfs_full = np.zeros((n_targets, n_folds), dtype=np.float32)
        perfs_no_qwen = np.zeros((n_targets, n_folds), dtype=np.float32)
        perfs_no_gs = np.zeros((n_targets, n_folds), dtype=np.float32)
        perfs_nuis_only = np.zeros((n_targets, n_folds), dtype=np.float32)

        def corr(yt, yp):
            yc = yt - yt.mean(axis=0)
            pc = yp - yp.mean(axis=0)
            den = np.sqrt((yc**2).sum(axis=0)) * np.sqrt((pc**2).sum(axis=0))
            r = np.zeros(yt.shape[1], dtype=np.float32)
            v = den > 1e-10
            r[v] = (yc * pc).sum(axis=0)[v] / den[v]
            return np.nan_to_num(np.clip(r, -1.0, 1.0), nan=0.0, posinf=0.0, neginf=0.0)

        for fold_idx, test_p in enumerate(unique_partitions):
            test_mask = (tr_partition_idx == test_p) & valid_mask
            train_mask = (tr_partition_idx != test_p) & valid_mask
            n_train = int(train_mask.sum())

            X_tr_bands, X_te_bands = [], []
            for bn in band_names:
                Xr = raw_bands[bn]
                Xtr_z, Xte_z = zscore_by_train(Xr[train_mask], Xr[test_mask])
                Xtr_z = np.nan_to_num(Xtr_z, nan=0.0, posinf=0.0, neginf=0.0)
                Xte_z = np.nan_to_num(Xte_z, nan=0.0, posinf=0.0, neginf=0.0)
                if Xr.shape[1] * N_LAGS > n_train:
                    nc = min(
                        max(int(n_train * FEATURE_BUDGET_RATIO) // N_LAGS, 1),
                        Xr.shape[1],
                        n_train - 1,
                    )
                    pca = PCA(n_components=nc, svd_solver="full")
                    Xtr_p = pca.fit_transform(np.clip(Xtr_z, -10, 10))
                    Xte_p = pca.transform(np.clip(Xte_z, -10, 10))
                    Xf = np.zeros((n_volumes, nc), dtype=np.float32)
                    Xf[train_mask] = Xtr_p
                    Xf[test_mask] = Xte_p
                else:
                    Xf = np.zeros((n_volumes, Xr.shape[1]), dtype=np.float32)
                    Xf[train_mask] = Xtr_z
                    Xf[test_mask] = Xte_z
                Xl = create_lagged_features(Xf, pb)
                X_tr_bands.append(Xl[train_mask].astype(np.float32))
                X_te_bands.append(Xl[test_mask].astype(np.float32))

            Ytr, Yte = zscore_by_train(Y[train_mask], Y[test_mask])
            Ytr = np.nan_to_num(Ytr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            Yte = np.nan_to_num(Yte, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            train_tp = tr_partition_idx[train_mask]
            inner_cv = PartitionCV(sorted(set(train_tp)), train_tp)
            batch = min(2000, n_targets)
            model = GroupRidgeCV(
                groups="input",
                cv=inner_cv,
                fit_intercept=False,
                solver="random_search",
                random_state=seed,
                solver_params=dict(
                    score_func=correlation_score,
                    n_iter=n_iter,
                    alphas=np.logspace(-5, 10, 20),
                    local_alpha=True,
                    jitter_alphas=True,
                    n_targets_batch=batch,
                    n_targets_batch_refit=batch,
                    n_alphas_batch=10,
                    progress_bar=False,
                    conservative=False,
                ),
            )
            model.fit(X_tr_bands, Ytr)
            Y_pred_b = [yp.cpu().numpy() for yp in model.predict(X_te_bands, split=True)]
            Y_pred_f = model.predict(X_te_bands).cpu().numpy()
            for bi, bn in enumerate(band_names):
                perfs[bn][:, fold_idx] = corr(Yte, Y_pred_b[bi])
            perfs_full[:, fold_idx] = corr(Yte, Y_pred_f)
            perfs_no_qwen[:, fold_idx] = corr(Yte, Y_pred_f - Y_pred_b[0])
            perfs_no_gs[:, fold_idx] = corr(Yte, Y_pred_f - Y_pred_b[1])
            perfs_nuis_only[:, fold_idx] = corr(Yte, Y_pred_b[2] + Y_pred_b[3] + Y_pred_b[4])
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ROI aggregation
        atlas_nii = data_dir / "neural" / "atlas" / "aal-spm12" / "ROI_MNI_V4.nii"
        atlas_txt = data_dir / "neural" / "atlas" / "aal-spm12" / "ROI_MNI_V4.txt"
        common_mask_path = data_dir / "neural" / "atlas" / "common-mask.npz"
        roi_lat = build_lateralized_roi_codes(atlas_txt)
        subj_mask = np.asarray(data["mask"], dtype=bool)
        subj_affine = np.asarray(data["mask_affine"])
        common_mask, common_affine, c2s_map = build_common_mask_and_indexing(
            {subject: (subj_mask, subj_affine, int(subj_mask.sum()))},
            common_mask_path=common_mask_path,
        )
        c2s = c2s_map[subject]
        roi_voxel_masks = precompute_roi_voxel_masks(
            common_mask, common_affine, str(atlas_nii), roi_lat
        )

        roi_rows = []
        wb_means = {}
        for bname, arr in [
            ("full", perfs_full),
            ("qwen", perfs["qwen"]),
            ("gamestate", perfs["gamestate"]),
            ("no_qwen", perfs_no_qwen),
            ("no_gamestate", perfs_no_gs),
            ("nuis_only", perfs_nuis_only),
        ]:
            pc = arr[c2s, :]
            wb_means[bname] = float(np.mean(pc))
            for (roi_short, side), vmask in roi_voxel_masks.items():
                nv = int(vmask.sum())
                if nv == 0:
                    continue
                for pi, part in enumerate(unique_partitions):
                    roi_rows.append(
                        {
                            "model": "joint_qwenL16_gamestate",
                            "variant": "joint",
                            "stream": "main",
                            "fit_condition": "with-nuisance",
                            "family": "Joint",
                            "backbone": "Joint",
                            "n_layers": 1,
                            "layer_idx": qwen_layer_idx,
                            "layer_depth": 0.4839,
                            "band": bname,
                            "ROI": roi_short,
                            "side": side,
                            "subject": subject,
                            "partition": int(part),
                            "performance": float(np.mean(pc[vmask, pi])),
                            "n_voxels": nv,
                        }
                    )

    dt_total = time.time() - t_start
    print(
        f"[{subject}] JOINT done in {dt_total:.1f}s (dl={t_dl:.1f}s): "
        f"full={wb_means['full']:.5f}, qwen={wb_means['qwen']:.5f}, gamestate={wb_means['gamestate']:.5f}",
        flush=True,
    )
    return {
        "subject": subject,
        "download_seconds": round(t_dl, 2),
        "total_seconds": round(dt_total, 2),
        "n_valid_volumes": int(valid_mask.sum()),
        "wb_means": wb_means,
        "roi_rows": roi_rows,
    }


@app.local_entrypoint()
def main(
    mode: str = "pilot",
    subjects: str = "sub-13",
    seed: int = 23,
    qwen_step: int = 1,
    batch_size: int = 4,
    out_prefix: str = "",
):
    subj_list = [s.strip() for s in subjects.split(",") if s.strip()]
    baselines_dir = REFIT_DIR / "data" / "baselines"
    results_dir = REFIT_DIR / "results"
    logs_dir = REFIT_DIR / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if mode == "joint":
        prefix = out_prefix or "joint"
        j_inputs = []
        for subj in subj_list:
            b_npz = baselines_dir / subj / "simple_baselines.npz"
            b_json = baselines_dir / subj / "simple_baselines.npz.alignment.json"
            j_inputs.append((subj, b_npz.read_bytes(), b_json.read_bytes(), 16, "base_gamestate_summary", seed))
        all_rows, summary_stats = [], []
        for res in fit_joint_subject.starmap(j_inputs):
            all_rows.extend(res["roi_rows"])
            summary_stats.append({k: v for k, v in res.items() if k != "roi_rows"})
        roi_csv = results_dir / f"{prefix}_roi.csv"
        if all_rows:
            with roi_csv.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                w.writeheader()
                w.writerows(all_rows)
        (logs_dir / f"{prefix}_run_summary.json").write_text(json.dumps(summary_stats, indent=2) + "\n")
        print(f"Wrote {roi_csv} ({len(all_rows)} rows)")
        return

    if mode == "pilot":
        jobs = make_pilot_jobs()
        out_prefix = out_prefix or "pilot"
    elif mode == "full":
        q_layers = list(range(1, 33, qwen_step))
        jobs = make_full_jobs(qwen_layers=q_layers)
        out_prefix = out_prefix or f"full_qstep{qwen_step}"
    elif mode in ("baseline_gamestate", "baseline_nuisance"):
        bname = (
            "base_gamestate_summary"
            if mode == "baseline_gamestate"
            else "base_nuisance_reward"
        )
        jobs = [
            {
                "model": bname,
                "variant": "baseline",
                "stream": "main",
                "family": "SimpleBaseline",
                "backbone": "NonNeural",
                "n_layers": 1,
                "layer_idx": 0,
                "layer": bname,
                "feature_relpath": "model-features/simple_baselines.npz",
            }
        ]
        out_prefix = out_prefix or mode
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(
        f"Launching mode={mode}, subjects={subj_list}, jobs_per_subject={len(jobs)}, batch_size={batch_size}"
    )

    inputs = []
    for subj in subj_list:
        b_npz = baselines_dir / subj / "simple_baselines.npz"
        b_json = baselines_dir / subj / "simple_baselines.npz.alignment.json"
        if not (b_npz.is_file() and b_json.is_file()):
            raise FileNotFoundError(f"Missing baseline archive for {subj}: {b_npz}")
        b_npz_bytes = b_npz.read_bytes()
        b_json_bytes = b_json.read_bytes()
        for start in range(0, len(jobs), batch_size):
            chunk = jobs[start : start + batch_size]
            inputs.append((subj, chunk, b_npz_bytes, b_json_bytes, seed))

    all_rows = []
    all_logs = []
    summary_stats = []

    for res in fit_subject.starmap(inputs):
        subj = res["subject"]
        print(
            f"Completed {subj}: total={res['total_seconds']}s "
            f"(dl={res['download_seconds']}s), gpu={res['gpu_name']}"
        )
        all_rows.extend(res["roi_rows"])
        all_logs.extend(res["job_logs"])
        summary_stats.append(
            {
                "subject": subj,
                "download_seconds": res["download_seconds"],
                "total_seconds": res["total_seconds"],
                "n_jobs": res["n_jobs"],
                "gpu_name": res["gpu_name"],
            }
        )

    roi_csv = results_dir / f"{out_prefix}_roi.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with roi_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Wrote {roi_csv} ({len(all_rows)} rows)")

    jobs_csv = logs_dir / f"{out_prefix}_job_timings.csv"
    if all_logs:
        with jobs_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_logs[0].keys()))
            writer.writeheader()
            writer.writerows(all_logs)
        print(f"Wrote {jobs_csv}")

    summary_json = logs_dir / f"{out_prefix}_run_summary.json"
    summary_json.write_text(json.dumps(summary_stats, indent=2) + "\n")
    print(f"Wrote {summary_json}")
