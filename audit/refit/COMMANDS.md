# Commands Log (`audit2/refit`)

Pinned upstream code: `github.com/botcs/reason-to-play-src` @ `d94b686666c34743356fef2b13b4b9c57f3ab994`
Pinned HF dataset: `csbotos/reason-to-play` @ `0c674c3ff19b64a55f3fba6d862f5fb828292b74`

## 0. Pre-flight & post-stage billing / app checks
```bash
~/work/modal-venv/bin/modal billing summary
~/work/modal-venv/bin/modal billing report --for today --show-resources
~/work/modal-venv/bin/modal app list
```

## 1. Download small metadata (`samples.npz`, `nuisance.npz`, `atlas/`) & cache master CSV subset
```bash
~/work/rtp-repro/run/.venv/bin/hf download csbotos/reason-to-play \
  --repo-type dataset --revision 0c674c3ff19b64a55f3fba6d862f5fb828292b74 \
  --include "neural/atlas/*" \
  --include "neural/sub-*/samples.npz" \
  --include "neural/sub-*/nuisance.npz" \
  --local-dir ~/work/rtp-repro/data2
```

## 2. Build sample-aligned simple baselines locally (`sub-12..32`)
```bash
nice -n 10 ~/work/rtp-repro/run/.venv/bin/python \
  ~/work/rtp-repro/audit2/refit/scripts/build_baselines.py \
  > ~/work/rtp-repro/audit2/refit/logs/build_baselines.log 2>&1
```

## 3. Stage 3: `sub-13` A10G pilot (15 fits, `seed=23`, `--max-level 8 --include-nuisance-bands`)
```bash
~/work/modal-venv/bin/modal run ~/work/rtp-repro/audit2/refit/scripts/modal_refit.py \
  --mode pilot --subjects sub-13 --seed 23 --batch-size 4 \
  2>&1 | tee ~/work/rtp-repro/audit2/refit/logs/pilot_sub13_a10g.log
```

## 4. Pilot verification vs `master_encoding_data.csv`
```bash
~/work/rtp-repro/run/.venv/bin/python ~/work/rtp-repro/audit2/refit/scripts/analyze_refit.py \
  --mode pilot --roi-csv ~/work/rtp-repro/audit2/refit/results/pilot_roi.csv
```

## 5. Stage 4a: Scale `base_gamestate_summary` to remaining 20 subjects (`sub-12, 14..32`)
```bash
SUBS=$(python3 -c 'print(",".join(f"sub-{i:02d}" for i in range(12,33) if i != 13))')
~/work/modal-venv/bin/modal run ~/work/rtp-repro/audit2/refit/scripts/modal_refit.py \
  --mode baseline_gamestate --subjects "$SUBS" --seed 23 --batch-size 1 \
  2>&1 | tee ~/work/rtp-repro/audit2/refit/logs/stage4a_gamestate.log
```

## 6. Stage 5a & 5b: Joint variance partitioning (`Qwen-9B L16 + GameSummary + nuisance`, `sub-12..28`, `n=17`)
```bash
~/work/modal-venv/bin/modal run ~/work/rtp-repro/audit2/refit/scripts/modal_refit.py \
  --mode joint --subjects "sub-12,sub-13,sub-14,sub-15,sub-16,sub-17,sub-18,sub-19,sub-20,sub-21" \
  --out-prefix joint_part1 2>&1 | tee ~/work/rtp-repro/audit2/refit/logs/stage5a_joint_part1.log

~/work/modal-venv/bin/modal run ~/work/rtp-repro/audit2/refit/scripts/modal_refit.py \
  --mode joint --subjects "sub-22,sub-23,sub-24,sub-25,sub-26,sub-27,sub-28" \
  --out-prefix joint_part2 2>&1 | tee ~/work/rtp-repro/audit2/refit/logs/stage5b_joint_part2.log
```

## 7. Full statistical analysis, nested CV, bootstrap CIs & figure generation
```bash
~/work/rtp-repro/run/.venv/bin/python ~/work/rtp-repro/audit2/refit/scripts/analyze_refit.py --mode full
```
