import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import torch
from flask import Blueprint, jsonify, request

from pretrain_studio import RUNS_DIR, read_log

ROOT = Path(__file__).parent
DATA = ROOT / "data_tr"
TEACHER_PAIRS = ROOT / "data_teacher" / "pairs.jsonl"

PRESETS = {
    "25m": {"params": 24.9e6, "block": 512, "args": []},
    "50m": {"params": 49.5e6, "block": 512, "args": []},
    "100m": {"params": 100.2e6, "block": 1024, "args": ["--batch", "8", "--accum", "16"]},
    "250m": {"params": 253.5e6, "block": 1024, "args": ["--batch", "4", "--accum", "32", "--checkpointing"]},
    "500m": {"params": 450.5e6, "block": 1024, "args": ["--batch", "4", "--accum", "32", "--checkpointing"]},
}
FLOPS = {"cuda": 2e13, "mps": 3e12, "cpu": 3e11}

bp = Blueprint("pretrain_jobs", __name__)


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.proc = None
        self.preset = None
        self.phase = None
        self.phases = []
        self.lines = deque(maxlen=60)
        self.partial = ""
        self.error = ""
        self.stopping = False
        self.finished = False
        self.started = 0.0


J = Job()


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def data_tokens():
    try:
        return json.loads((DATA / "train_state.json").read_text())["tokens"]
    except (OSError, ValueError, KeyError):
        return 0


def needed_tokens(preset):
    return int(20 * PRESETS[preset]["params"] // 1e6 * 1e6)


def run_progress(name):
    d = RUNS_DIR / name
    if not (d / "log.jsonl").exists():
        return None
    train, val, last = read_log(d)
    step, total = last.get("step", 0), last.get("total") or 0
    return {"step": step, "total": total, "done": bool(total) and step >= total,
            "val": val[-1][1] if val else None, "tok_s": last.get("tok_s"),
            "saved": (d / "ckpt.pt").exists()}


def preset_info(name, dev):
    p = PRESETS[name]
    tokens = needed_tokens(name)
    run = run_progress(f"tr{name}")
    tok_s = run["tok_s"] if run and run["tok_s"] else FLOPS[dev] / (6 * p["params"])
    left = tokens * (1 - (run["step"] / run["total"] if run and run["total"] else 0))
    return {"name": name, "params": p["params"], "block": p["block"], "tokens": tokens,
            "disk_gb": round(tokens * 2 / 1e9, 1), "hours": round(left / tok_s / 3600, 1),
            "measured": bool(run and run["tok_s"]), "run": run, "sft": run_progress(f"tr{name}-sft")}


def phases_for(preset, sft):
    py = [sys.executable, "-u"]
    out = f"runs/tr{preset}"
    phases = []
    run = run_progress(f"tr{preset}")
    trained = run is not None and run["done"]
    if not trained and (data_tokens() < needed_tokens(preset) or not (DATA / "tokenizer.json").exists()):
        phases.append(("veri", py + ["pretrain/prepare.py", "--tokens", str(needed_tokens(preset)), "--out", "data_tr"], None))
    if not trained:
        phases.append(("ön eğitim", py + ["pretrain/train.py", "--preset", preset, "--data", "data_tr", "--out", out]
                       + PRESETS[preset]["args"], ROOT / out))
    if sft:
        sources = "alpaca,kai" + (",teacher" if TEACHER_PAIRS.exists() else "")
        phases.append(("SFT", py + ["pretrain/sft.py", "--base", out, "--out", out + "-sft", "--sources", sources],
                       ROOT / (out + "-sft")))
    return phases


def add_output(chunk):
    text = J.partial + chunk
    parts = text.replace("\r\n", "\n").split("\n")
    J.partial = parts.pop()
    for part in parts:
        line = part.split("\r")[-1].rstrip()
        if line:
            J.lines.append(line)


def keep_awake(on):
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
    elif sys.platform == "darwin":
        if on and not getattr(J, "awake", None):
            J.awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        elif not on and getattr(J, "awake", None):
            J.awake.terminate()
            J.awake = None


def worker(phases):
    keep_awake(True)
    try:
        run_phases(phases)
    finally:
        keep_awake(False)
        J.proc = None
        J.phase = None
        J.finished = not J.error and not J.stopping


def run_phases(phases):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    for name, cmd, _ in phases:
        if J.stopping:
            break
        J.phase = name
        J.lines.append(f"▶ {name}: {' '.join(cmd[2:])}")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        J.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  creationflags=flags)
        while True:
            chunk = J.proc.stdout.read1(4096) if hasattr(J.proc.stdout, "read1") else J.proc.stdout.read(1)
            if not chunk:
                break
            with J.lock:
                add_output(chunk.decode("utf-8", errors="replace"))
        code = J.proc.wait()
        with J.lock:
            if J.partial.strip():
                J.lines.append(J.partial.split("\r")[-1].strip())
            J.partial = ""
        if J.stopping:
            J.lines.append("■ Durduruldu. Aynı boyutla tekrar başlatınca kaldığı yerden devam eder.")
            break
        if code != 0:
            J.error = f"{name} adımı hata verdi (kod {code}). Ayrıntı aşağıdaki çıktıda."
            break


def running():
    return J.thread is not None and J.thread.is_alive()


def job_state():
    with J.lock:
        return {"running": running(), "preset": J.preset, "phase": J.phase, "phases": [p[0] for p in J.phases],
                "lines": list(J.lines) + ([J.partial.split("\r")[-1]] if J.partial.strip() else []),
                "error": J.error, "stopping": J.stopping and running(), "finished": J.finished,
                "elapsed": round(time.time() - J.started) if J.started else 0}


@bp.get("/api/tr/train/state")
def api_state():
    dev = device()
    return jsonify(device=dev, data_tokens=data_tokens(), teacher=TEACHER_PAIRS.exists(),
                   presets=[preset_info(n, dev) for n in PRESETS], job=job_state())


@bp.post("/api/tr/train/start")
def api_start():
    body = request.json or {}
    preset = body.get("preset")
    if preset not in PRESETS:
        return jsonify(error="Bilinmeyen model boyutu."), 400
    if running():
        return jsonify(error="Zaten bir eğitim sürüyor. Önce durdur."), 409
    J.preset, J.error, J.stopping, J.finished, J.started = preset, "", False, False, time.time()
    J.lines.clear()
    J.phases = phases_for(preset, bool(body.get("sft", True)))
    for _, _, out in J.phases:
        if out:
            (out / "STOP").unlink(missing_ok=True)
    J.thread = threading.Thread(target=worker, args=(J.phases,), daemon=True)
    J.thread.start()
    return jsonify(job=job_state())


@bp.post("/api/tr/train/stop")
def api_stop():
    if not running():
        return jsonify(job=job_state())
    J.stopping = True
    out = next((o for n, _, o in J.phases if n == J.phase), None)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "STOP").write_text("1")
        J.lines.append("… son adım kaydedilip duruluyor")
    elif J.proc:
        J.proc.terminate()
    return jsonify(job=job_state())
