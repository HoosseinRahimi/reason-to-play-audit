"""Rebuild the episode table by running the release CLI (analysis.behavioral.episodes)
once per input file, as a memory-aware scheduler (sandbox has ~2.9 GB usable RAM; one
human file peaks ~1.5 GB, so the single `--workers 2` run was OOM-killed, see
logs/04_episodes_full.log). Merging the chunk CSVs in sorted-file order reproduces the
row order of a single run (pool.map is order preserving). Resumable: finished chunks are skipped.
"""
import csv, subprocess, sys, time, json
from pathlib import Path
sys.path.insert(0, "upstream")
ROOT = Path("data/behavior"); OUT = Path("out"); CH = OUT / "chunks"
import os
PY = os.environ.get("PYTHON", sys.executable)
BUDGET_GB = float(os.environ.get("BUDGET_GB", 2.3))
MAX_PROCS = int(os.environ.get("MAX_PROCS", 0)) or None  # optional cap on concurrent chunk processes (default: memory budget only)
def human_files():
    return sorted(ROOT.glob("human/sub-*/*/elaborate.human.replay.json.gz"))
def lrm_files():
    return sorted((ROOT / "lrm").rglob("*.generative.replay.json.gz"))
jobs = []
for f in human_files():
    rel = f.relative_to(ROOT).as_posix().replace("/", "__")
    jobs.append(("human", f, CH / f"H_{rel}.csv", 0.3 + 1.0 * f.stat().st_size / 1e6, ["--human-data", str(f)]))
for f in lrm_files():
    rel = f.relative_to(ROOT).as_posix().replace("/", "__")
    jobs.append(("lrm", f, CH / f"L_{rel}.csv", 0.3 + 0.13 * f.stat().st_size / 1e6, ["--replays", str(f)]))
CH.mkdir(parents=True, exist_ok=True)
todo = [j for j in jobs if not j[2].exists()]
todo.sort(key=lambda j: -j[3])  # biggest first so they run mostly alone
print(f"{len(jobs)} chunks, {len(todo)} to do", flush=True)
running = []  # (proc, est, job, start, tmp)
done = 0; peak = 0.0
t0 = time.time()
def reap():
    global done
    for r in running[:]:
        p, est, j, st, tmp = r
        if p.poll() is not None:
            running.remove(r)
            if p.returncode == 0:
                tmp.rename(j[2]); done += 1
            else:
                print("FAILED", j[1], "rc", p.returncode, flush=True)
                tmp.with_suffix(".fail").write_text(f"rc={p.returncode}")
while todo or running:
    reap()
    used = sum(r[1] for r in running)
    started = False
    for j in todo[:]:
        if not running or (used + j[3] <= BUDGET_GB and (MAX_PROCS is None or len(running) < MAX_PROCS)):
            tmp = j[2].with_suffix(".tmp")
            cmd = [PY, "-m", "analysis.behavioral.episodes", *j[4], "--workers", "1", "--output", str(tmp)]
            lg = open(CH / (j[2].stem + ".log"), "w")
            p = subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT)
            running.append((p, j[3], j, time.time(), tmp)); todo.remove(j); used += j[3]; started = True
            break
    if not started:
        time.sleep(1)
    if done % 20 == 0 and done:
        print(f"{done}/{len(jobs)-len(todo)-len(running)} done, {len(todo)} queued, {time.time()-t0:.0f}s", flush=True)
        done += 1
print("all chunks finished", time.time() - t0, flush=True)
