#!/usr/bin/env python3
"""Load all released EfficientZero and DDQN checkpoints on CPU, list modules, hooks, shapes, and compare configs."""

import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if (REPO_ROOT / "upstream").is_dir():
    sys.path.insert(0, str(REPO_ROOT / "upstream"))

import agents.efficientzero as ez_pkg  # noqa: E402
from agents.efficientzero.extract_traces import (
    ActivationTraceRecorder,
    _load_config,
    _locate_run_directory,
    load_hidden_state_extractor,
)
from analysis.neural.prepare_inputs import (
    EZ_DYNAMICS_REWARD_LAYERS,
    EZ_LAYERS,
    EZ_REPRESENTATION_LAYERS,
    EZ_VALUE_POLICY_LAYERS,
)

DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data"))
CKPT_ROOT = DATA_DIR / "checkpoints"
OUT_DIR = Path(__file__).resolve().parent
TRACE_LAYERS_PATH = Path(ez_pkg.__file__).parent / "trace_layers.json"


def main():
    ez_ckpts = sorted((CKPT_ROOT / "efficientzero").rglob("model_*.p"))
    print(f"Found {len(ez_ckpts)} EZ checkpoints")

    configs_summary = []
    all_module_names = None

    for ckpt in ez_ckpts:
        run_dir = _locate_run_directory(ckpt)
        cfg = _load_config(run_dir, override=None)
        ext = load_hidden_state_extractor(ckpt, device="cpu")
        model = ext.model

        # Parameter count
        n_params = sum(p.numel() for p in model.parameters())
        # State dict check
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd_keys = len(sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd)

        # Record modules and trace hooks on dummy forward pass
        trace_layers_path = TRACE_LAYERS_PATH
        trace_layers = json.loads(trace_layers_path.read_text())

        rec = ActivationTraceRecorder(flatten=True, allowed_layers=None)
        rec.attach(model)
        avail_hooks = sorted(rec._available_layers)

        obs_shape = list(cfg.env.obs_shape)
        n_stack = int(cfg.env.n_stack)
        dummy_obs = torch.zeros(1, obs_shape[0] * n_stack, obs_shape[1], obs_shape[2])
        dummy_act = torch.zeros(1, 1)
        with torch.no_grad():
            rec.set_context(0, "initial")
            state, val, pol = model.initial_inference(dummy_obs, training=True)
            proj = model.projection_model(state)
            _ = model.projection_head_model(proj)
            rec.set_context(0, "recurrent")
            _ = model.recurrent_inference(state, dummy_act, None if not cfg.model.value_prefix else (torch.zeros(1, 1, cfg.model.lstm_hidden_size), torch.zeros(1, 1, cfg.model.lstm_hidden_size)), training=True)
            rec.clear_context()

        hook_shapes = {}
        for k, entries in rec.traces.items():
            hook_shapes[k] = {
                "phases": [e["phase"] for e in entries],
                "shapes": [list(s) for s in entries[0]["shapes"]],
                "flat_dim": int(entries[0]["activation"].numel()) if not isinstance(entries[0]["activation"], tuple) else [int(x.numel()) for x in entries[0]["activation"]],
            }
        rec.close()

        if all_module_names is None:
            all_module_names = [(name, type(mod).__name__) for name, mod in model.named_modules() if name]
            print(f"\nTotal named_modules in EZ: {len(all_module_names)}")
            print(f"Total traceable leaf hooks (ActivationTraceRecorder): {len(avail_hooks)}")

        cfg_flat = {
            "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
            "game": str(cfg.env.game),
            "obs_shape": list(cfg.env.obs_shape),
            "gray_scale": bool(cfg.env.gray_scale),
            "image_based": bool(cfg.env.image_based),
            "n_stack": int(cfg.env.n_stack),
            "n_skip": int(cfg.env.n_skip),
            "initial_level": int(cfg.env.initial_level),
            "curriculum_levels": list(cfg.env.curriculum.levels),
            "curriculum_force_advance_steps": int(cfg.env.curriculum.force_advance_steps),
            "curriculum_win_threshold": float(cfg.env.curriculum.win_threshold),
            "num_simulations": int(cfg.mcts.num_simulations),
            "training_steps": int(cfg.train.training_steps),
            "lr": float(cfg.optimizer.lr),
            "discount": float(cfg.rl.discount),
            "batch_size": int(cfg.train.batch_size),
            "num_blocks": int(cfg.model.num_blocks),
            "num_channels": int(cfg.model.num_channels),
            "reduced_channels": int(cfg.model.reduced_channels),
            "fc_layers": list(cfg.model.fc_layers),
            "down_sample": bool(cfg.model.down_sample),
            "action_embedding": bool(cfg.model.action_embedding),
            "action_embedding_dim": int(cfg.model.action_embedding_dim),
            "value_prefix": bool(cfg.model.value_prefix),
            "lstm_hidden_size": int(cfg.model.lstm_hidden_size),
            "n_params": n_params,
            "sd_keys": sd_keys,
            "loaded_ok": True,
        }
        configs_summary.append(cfg_flat)
        print(f"  Loaded OK: {cfg_flat['game']} | ckpt={ckpt.name} | obs={cfg_flat['obs_shape']}*stack{cfg_flat['n_stack']} | gray={cfg_flat['gray_scale']} | levels={cfg_flat['curriculum_levels']} | params={n_params:,}")

    print("\n=== 15 trace_layers.json hooks & shapes ===")
    for i, name in enumerate(json.loads(TRACE_LAYERS_PATH.read_text())):
        info = hook_shapes.get(name, {})
        group = (
            "rep" if name in EZ_REPRESENTATION_LAYERS else
            "vp" if name in EZ_VALUE_POLICY_LAYERS else
            "dyn_rew" if name in EZ_DYNAMICS_REWARD_LAYERS else "other"
        )
        print(f"  [{i:2d}] ({group:7s}) {name:45s} | flat={info.get('flat_dim')} | shapes={info.get('shapes')} | phases={info.get('phases')}")

    print("\n=== ALL traceable leaf hooks in EZ ===")
    for name in avail_hooks:
        info = hook_shapes.get(name, {})
        in_15 = "*" if name in EZ_LAYERS else " "
        print(f"  {in_15} {name:50s} | flat={info.get('flat_dim')} | shapes={info.get('shapes')}")

    # Also check DDQN checkpoint
    ddqn_ckpt = CKPT_ROOT / "ddqn" / "avoidGeorge_vgfmri4" / "trial-01" / "sequential.pt"
    ddqn_sd = torch.load(ddqn_ckpt, map_location="cpu", weights_only=True)
    print(f"\n=== DDQN checkpoint: {ddqn_ckpt.relative_to(REPO_ROOT)} ===")
    for k, v in ddqn_sd.items():
        print(f"  {k:25s} shape={tuple(v.shape)} dtype={v.dtype}")

    out = {
        "ez_configs": configs_summary,
        "ez_15_trace_layers": {name: hook_shapes.get(name) for name in EZ_LAYERS},
        "ez_all_traceable_hooks": hook_shapes,
        "ez_named_modules": all_module_names,
        "ddqn_state_dict": {k: list(v.shape) for k, v in ddqn_sd.items()},
    }
    (OUT_DIR / "ez_ddqn_architecture.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {OUT_DIR / 'ez_ddqn_architecture.json'}")


if __name__ == "__main__":
    main()
