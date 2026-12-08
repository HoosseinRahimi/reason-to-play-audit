#!/usr/bin/env python3
"""Run the full behavioural reproduction (./reproduce.sh, full mode) of arXiv 2605.08019
("Reason to Play") on Modal, CPU only.

    pip install modal && modal setup          # once
    modal run space/modal_app.py              # from the repository root (or any cwd)

What happens: one CPU container (default 8 cores / 32 GiB, 3 h timeout, max 1 container,
no Volumes) copies this `space/` folder (without data/, out/, results/, figures/, logs/,
.venv/, upstream/ so that every output is regenerated, not reused), installs
`requirements.txt` (Python 3.12; upstream code pinned to botcs/reason-to-play-src@d94b686),
downloads the pinned dataset subset (csbotos/reason-to-play@0c674c3, ~1.5 GB) into the
container's ephemeral disk, runs `./reproduce.sh`, and sends back a tarball with
results/, figures/, logs/ and the small summary CSVs from out/ (never the raw data).
The local entrypoint unpacks it into `space/modal_run/outputs/` and writes
`space/modal_run/run_info.json` (wall time, exit code, resources).

Environment overrides (read locally): RTP_CPUS (default 8), RTP_MEMORY_GIB (default 32).
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

SPACE_DIR = Path(__file__).resolve().parent
CPUS = int(os.environ.get("RTP_CPUS", "8"))
MEMORY_GIB = int(os.environ.get("RTP_MEMORY_GIB", "32"))
REMOTE_DIR = "/root/space"
# Not copied into the container: raw data / scratch / previous outputs (so nothing stale is reused).
EXCLUDE_TOP = {"data", "out", "results", "figures", "logs", ".venv", "upstream", "modal_run", "audit"}

app = modal.App("rtp-behaviour-reproduction")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .add_local_file(str(SPACE_DIR / "requirements.txt"), "/tmp/requirements.txt", copy=True)
    .run_commands("pip install -r /tmp/requirements.txt")
    .add_local_dir(
        str(SPACE_DIR),
        REMOTE_DIR,
        ignore=lambda p: (
            "__pycache__" in p.parts
            or p.name.endswith(".pyc")
            or (SPACE_DIR in p.parents and p.relative_to(SPACE_DIR).parts[0] in EXCLUDE_TOP)
            or (SPACE_DIR not in p.parents and p.parts[0] in EXCLUDE_TOP)
        ),
    )
)


def _pack(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for d in ("results", "figures", "logs"):
            if (root / d).exists():
                tar.add(root / d, arcname=d)
        out = root / "out"
        if out.exists():
            for p in sorted(out.rglob("*")):
                rel = p.relative_to(root)
                if "chunks" in rel.parts:  # ~385 per-file chunk CSVs/logs; merged table is kept
                    continue
                tar.add(p, arcname=str(rel), recursive=False)
    return buf.getvalue()


@app.function(image=image, cpu=CPUS, memory=MEMORY_GIB * 1024, timeout=3 * 3600, max_containers=1)
def run_reproduction() -> dict:
    root = Path(REMOTE_DIR)
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        BUDGET_GB=str(max(2.0, MEMORY_GIB - 4)),  # RAM budget for concurrent chunk jobs
        MAX_PROCS=str(CPUS),
        PYTHONUNBUFFERED="1",
    )
    t0 = time.time()
    (root / "logs").mkdir(exist_ok=True)
    log_path = root / "logs" / "modal_run.log"
    with log_path.open("w") as lg:
        proc = subprocess.Popen(
            ["bash", "./reproduce.sh"], cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            lg.write(line)
        rc = proc.wait()
    wall = time.time() - t0
    info = {
        "returncode": rc,
        "wall_seconds": round(wall, 1),
        "cpus_requested": CPUS,
        "memory_gib_requested": MEMORY_GIB,
        "cpu_count_visible": os.cpu_count(),
        "python": sys.version.split()[0],
        "started_unix": t0,
    }
    (root / "logs" / "modal_run_info.json").write_text(json.dumps(info, indent=2))
    return {"info": info, "tarball": _pack(root)}


@app.local_entrypoint()
def main():
    dest = SPACE_DIR / "modal_run"
    (dest / "outputs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = run_reproduction.remote()
    info = res["info"]
    info["client_wall_seconds_incl_image_build"] = round(time.time() - t0, 1)
    with tarfile.open(fileobj=io.BytesIO(res["tarball"]), mode="r:gz") as tar:
        tar.extractall(dest / "outputs", filter="data")
    (dest / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    if info["returncode"] != 0:
        raise SystemExit(f"reproduce.sh failed (rc={info['returncode']}); see {dest}/outputs/logs/modal_run.log")
