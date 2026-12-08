#!/usr/bin/env python3
"""
Modal runner: nuisance-only control for the Reason-to-Play encoding pipeline.

Formulation (upstream-supported, no upstream code modified):
  run_encoding_model(..., include_nuisance_bands=True) always fits a 'main' band plus the
  identity / button / time nuisance bands (analysis/neural/encoding.py, DEFAULT_BANDS=['main']).
  We feed a degenerate 'main' band: one constant column (value 1 on 'valid' rows, 0 elsewhere).
  zscore_by_train() maps a zero-variance column to exactly 0 (encoding.py:447-457), so the band
  carries no information and its predicted contribution is 0; band=full is then the
  nuisance-bands-only prediction, fitted with the same GroupRidgeCV random search, seed, folds.
  Variants:
    allrows  : constant 1 on all rows (valid mask = all TRs, like GameSummary/EZ/DDQN)
    qwenmask : 1 only on rows where Qwen3.5-9B layer 16 has a non-zero feature row (the rows
               used by the released Qwen fits; encoding.py:313 valid_mask)
App prefix rtp-null-; no volumes; ephemeral (stops when the entrypoint returns).
"""
from __future__ import annotations
import csv, gc, hashlib, json, tempfile, time
from pathlib import Path
import modal

UPSTREAM_REV = "d94b686666c34743356fef2b13b4b9c57f3ab994"
DATASET_REPO = "csbotos/reason-to-play"
DATASET_REV = "0c674c3ff19b64a55f3fba6d862f5fb828292b74"
HERE = Path(__file__).resolve().parent
REFIT_DIR = Path.home() / "work/rtp-repro/audit2/refit"
QWEN_REL = "model-features/lrm/qwen3.5-9b/elaborate--all--main.npz"
QWEN_KEY = "llm_qwen35_9b__all__main_layer_16_aligned"

app = modal.App("rtp-null-control")
# identical to audit2/refit/scripts/modal_refit.py so that the cached image layers are reused
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch", "numpy==2.5.5", "scipy==1.18.1", "scikit-learn==1.9.1", "pandas==3.1.2",
        "nibabel==5.5.0", "nilearn==0.14.1", "himalaya==0.4.11", "huggingface-hub==1.33.0",
        "hf-xet==1.8.0", "tqdm==4.70.1",
    )
    .pip_install(
        f"reason-to-play[analysis,download] @ git+https://github.com/botcs/reason-to-play-src.git@{UPSTREAM_REV}"
    )
)


@app.function(image=image, gpu="A10G", cpu=2.0, memory=8192, timeout=1800, max_containers=8)
def fit_null(subject: str, variants: list, baseline_npz_bytes: bytes, baseline_json_bytes: bytes,
             seed: int = 23, max_level: int = 8) -> dict:
    import numpy as np, torch
    from huggingface_hub import snapshot_download
    from analysis.neural.encoding import run_encoding_model
    from analysis.neural.roi import (build_common_mask_and_indexing, build_lateralized_roi_codes,
                                     precompute_roi_voxel_masks)
    torch.set_float32_matmul_precision("high")
    t0 = time.time()
    need_qwen = "qwenmask" in variants
    with tempfile.TemporaryDirectory(prefix=f"rtp_null_{subject}_") as tmpdir:
        tmp = Path(tmpdir); data_dir = tmp / "dataset"; out_dir = tmp / "out"; out_dir.mkdir()
        pats = ["neural/atlas/aal-spm12/ROI_MNI_V4.nii", "neural/atlas/aal-spm12/ROI_MNI_V4.txt",
                "neural/atlas/common-mask.npz", f"neural/{subject}/bold.npz",
                f"neural/{subject}/bold.npz.alignment.json", f"neural/{subject}/samples.npz",
                f"neural/{subject}/nuisance.npz", f"neural/{subject}/nuisance.npz.alignment.json"]
        if need_qwen:
            pats += [f"neural/{subject}/{QWEN_REL}", f"neural/{subject}/{QWEN_REL}.alignment.json"]
        snapshot_download(repo_id=DATASET_REPO, repo_type="dataset", revision=DATASET_REV,
                          allow_patterns=pats, local_dir=str(data_dir))
        t_dl = time.time() - t0
        sd = data_dir / "neural" / subject
        # binding fields from the already-built (verified) baseline archive
        import io
        with np.load(io.BytesIO(baseline_npz_bytes), allow_pickle=False) as b:
            bind = {k: b[k] for k in b.files if k.startswith("alignment_")}
            n = b["base_nuisance_reward_aligned"].shape[0]
        masks = {"allrows": np.ones(n, dtype=bool)}
        if need_qwen:
            with np.load(sd / QWEN_REL, allow_pickle=False) as q:
                masks["qwenmask"] = np.asarray(q[QWEN_KEY]).sum(axis=1) != 0
        atlas_nii = data_dir / "neural/atlas/aal-spm12/ROI_MNI_V4.nii"
        atlas_txt = data_dir / "neural/atlas/aal-spm12/ROI_MNI_V4.txt"
        roi_lat = build_lateralized_roi_codes(atlas_txt)
        with np.load(sd / "bold.npz", allow_pickle=False) as bd:
            sm = np.asarray(bd["mask"], dtype=bool); sa = np.asarray(bd["mask_affine"])
        cm, ca, c2s_all = build_common_mask_and_indexing({subject: (sm, sa, int(sm.sum()))},
                                                        common_mask_path=data_dir / "neural/atlas/common-mask.npz")
        c2s = c2s_all[subject]
        roi_vox = precompute_roi_voxel_masks(cm, ca, str(atlas_nii), roi_lat)
        base_doc = json.loads(baseline_json_bytes)
        rows, logs = [], []
        for variant in variants:
            tv = time.time()
            vm = masks[variant]
            name = f"base_null_{variant}"
            feat = sd / "model-features" / f"null_{variant}.npz"
            feat.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(feat, **{f"{name}_aligned": vm.astype(np.float32).reshape(-1, 1)}, **bind)
            doc = dict(base_doc)
            doc["feature_sha256"] = hashlib.sha256(feat.read_bytes()).hexdigest()
            Path(str(feat) + ".alignment.json").write_text(json.dumps(doc, indent=2))
            run_encoding_model(subject=subject, data_dir=data_dir, output_dir=out_dir, layer=name,
                               max_level=max_level, include_nuisance_bands=True, backend="torch_cuda",
                               seed=seed, feature_file=feat)
            dt = time.time() - tv
            res = out_dir / subject / f"encoding_results_{name}_with_nuisance.npz"
            with np.load(res, allow_pickle=False) as d:
                parts = np.asarray(d["partition_ids"]); bands = [str(x) for x in d["band_names"]] + ["full"]
                nvalid = int(d["n_valid_volumes"]); nvol = int(d["n_volumes"]); wb = {}
                for band in bands:
                    perf = np.asarray(d[f"performances_{band}"])[c2s, :]
                    wb[band] = float(perf.mean())
                    for (roi, side), vmask in roi_vox.items():
                        nv = int(vmask.sum())
                        if nv == 0: continue
                        for pi in range(len(parts)):
                            rows.append(dict(model=name, variant=variant, fit_condition="with-nuisance",
                                             band=band, ROI=roi, side=side, subject=subject,
                                             partition=int(parts[pi]), performance=float(perf[vmask, pi].mean()),
                                             n_voxels=nv))
            res.unlink(missing_ok=True); gc.collect(); torch.cuda.empty_cache()
            logs.append(dict(subject=subject, variant=variant, wall_seconds=round(dt, 2), n_volumes=nvol,
                             n_valid_volumes=nvalid, invalid_rows=json.dumps([int(i) for i in np.flatnonzero(~vm)]),
                             **{f"wb_mean_r_{k}": round(v, 6) for k, v in wb.items()}))
            print(f"[{subject}] {variant}: {dt:.1f}s valid={nvalid}/{nvol} wb={wb}", flush=True)
    return dict(subject=subject, download_seconds=round(t_dl, 2), total_seconds=round(time.time() - t0, 2),
                rows=rows, logs=logs)


@app.local_entrypoint()
def main(subjects: str = "sub-13", variants: str = "allrows,qwenmask", out_prefix: str = "null", seed: int = 23):
    subs = [s.strip() for s in subjects.split(",") if s.strip()]
    vs = [v.strip() for v in variants.split(",") if v.strip()]
    inputs = []
    for s in subs:
        b = REFIT_DIR / "data/baselines" / s
        inputs.append((s, vs, (b / "simple_baselines.npz").read_bytes(),
                       (b / "simple_baselines.npz.alignment.json").read_bytes(), seed))
    allrows, alllogs, summ = [], [], []
    for r in fit_null.starmap(inputs):
        allrows += r["rows"]; alllogs += r["logs"]
        summ.append({k: r[k] for k in ("subject", "download_seconds", "total_seconds")})
        print("done", r["subject"], r["total_seconds"], flush=True)
    res = HERE.parent / "results"; res.mkdir(exist_ok=True)
    with open(res / f"{out_prefix}_roi.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys())); w.writeheader(); w.writerows(allrows)
    with open(res / f"{out_prefix}_timings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(alllogs[0].keys())); w.writeheader(); w.writerows(alllogs)
    (res / f"{out_prefix}_summary.json").write_text(json.dumps(summ, indent=2))
    print("wrote", len(allrows), "rows")
