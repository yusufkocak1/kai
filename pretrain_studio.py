import json
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from flask import Blueprint, jsonify, request

from model import GPT, GPTConfig

ROOT = Path(__file__).parent
RUNS_DIR = ROOT / "runs"
LIVE_SECONDS = 90

bp = Blueprint("pretrain_studio", __name__)


class Studio:
    def __init__(self):
        self.lock = threading.Lock()
        self.run = None
        self.model = None
        self.tok = None
        self.step = 0
        self.mtime = 0.0
        self.device = "cpu"
        self.ctx = None


S = Studio()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def run_dir(name):
    d = RUNS_DIR / Path(str(name)).name
    if not (d / "ckpt.pt").exists():
        raise FileNotFoundError("Bu eğitim klasöründe kayıtlı model yok (ckpt.pt).")
    return d


def read_log(d):
    path = d / "log.jsonl"
    train, val, last = [], [], {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "val" in r:
                val.append([r["step"], r["val"]])
            elif "loss" in r:
                train.append([r["step"], r["loss"]])
                last = r
    return train, val, last


def tokenizer_path(d, ck_args):
    own = d / "tokenizer.json"
    return own if own.exists() else resolve(ck_args["data"]) / "tokenizer.json"


def run_info(d):
    config = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    train, val, last = read_log(d)
    log_path = d / "log.jsonl"
    live = log_path.exists() and time.time() - log_path.stat().st_mtime < LIVE_SECONDS
    tok = d / "tokenizer.json"
    return {
        "run": d.name,
        "params": config.get("params"),
        "preset": config.get("preset"),
        "block": config.get("block_size"),
        "sft": tok.exists() and "<|assistant|>" in tok.read_text(encoding="utf-8")[:300_000],
        "step": last.get("step") or (train[-1][0] if train else 0),
        "total": last.get("total"),
        "loss": last.get("loss"),
        "val": val[-1][1] if val else None,
        "tok_s": last.get("tok_s"),
        "live": live,
        "saved_at": (d / "ckpt.pt").stat().st_mtime,
    }


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_run(name):
    from tokenizers import Tokenizer
    from contextlib import nullcontext
    d = run_dir(name)
    mtime = (d / "ckpt.pt").stat().st_mtime
    ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
    tok = Tokenizer.from_file(str(tokenizer_path(d, ck["args"])))
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    device = pick_device()
    model.to(device).eval()
    if device == "cuda":
        ctx = torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        ctx = nullcontext()
    with S.lock:
        S.run, S.model, S.tok, S.step, S.mtime, S.device, S.ctx = d.name, model, tok, ck["step"], mtime, device, ctx


def state():
    if S.model is None:
        return {"loaded": False, "device": pick_device()}
    d = RUNS_DIR / S.run
    newer = (d / "ckpt.pt").exists() and (d / "ckpt.pt").stat().st_mtime > S.mtime + 1
    return {"loaded": True, "run": S.run, "step": S.step, "device": S.device, "params": S.model.num_params(),
            "block": S.model.cfg.block_size, "vocab": S.tok.get_vocab_size(),
            "chat": S.tok.token_to_id("<|assistant|>") is not None, "newer": newer}


def need_model():
    if S.model is None:
        raise RuntimeError("Önce soldan bir model aç.")


def prompt_ids(prompt, chat):
    if chat:
        prompt = f"<|user|>\n{prompt.strip()}\n<|assistant|>\n"
    return S.tok.encode(prompt).ids


def label(i):
    return S.tok.decode([i], skip_special_tokens=False)


@torch.no_grad()
def next_probs(ids):
    x = torch.tensor([ids[-S.model.cfg.block_size:]], device=S.device)
    with S.ctx:
        logits, _ = S.model(x)
    return F.softmax(logits[0, -1].float(), dim=-1)


@bp.get("/api/tr/runs")
def api_runs():
    runs = []
    if RUNS_DIR.exists():
        for ck in sorted(RUNS_DIR.glob("*/ckpt.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                runs.append(run_info(ck.parent))
            except Exception as e:
                runs.append({"run": ck.parent.name, "error": str(e)})
    return jsonify(runs=runs, state=state(), runs_dir=str(RUNS_DIR))


@bp.get("/api/tr/log/<name>")
def api_log(name):
    d = RUNS_DIR / Path(name).name
    train, val, last = read_log(d)
    step = max(1, len(train) // 600)
    return jsonify(train=train[::step] + train[-1:], val=val, last=last)


@bp.post("/api/tr/load")
def api_load():
    try:
        load_run(request.json.get("run", ""))
    except Exception as e:
        return jsonify(error=f"Açılamadı: {e}"), 400
    return jsonify(state())


@bp.get("/api/tr/state")
def api_state():
    return jsonify(state())


@bp.post("/api/tr/next")
def api_next():
    try:
        need_model()
    except RuntimeError as e:
        return jsonify(error=str(e)), 409
    body = request.json
    with S.lock:
        ids = prompt_ids(body.get("prompt", ""), bool(body.get("chat")))
        if not ids:
            ids = [S.tok.token_to_id("<|endoftext|>")]
        probs = next_probs(ids)
        top = torch.topk(probs, 12)
    return jsonify(next=[{"id": int(i), "token": label(int(i)), "p": round(float(p), 4)}
                         for p, i in zip(top.values, top.indices)])


@bp.post("/api/tr/generate")
def api_generate():
    try:
        need_model()
    except RuntimeError as e:
        return jsonify(error=str(e)), 409
    body = request.json
    chat = bool(body.get("chat"))
    temperature = max(0.0, float(body.get("temperature", 0.8)))
    top_k = max(1, int(body.get("top_k", 50)))
    max_tokens = min(400, max(1, int(body.get("max_tokens", 120))))
    eot = S.tok.token_to_id("<|endoftext|>")
    gen = torch.Generator().manual_seed(int(body.get("seed", time.time_ns() % 2**31)))
    out = []
    t0 = time.time()
    with S.lock:
        ids = prompt_ids(body.get("prompt", ""), chat) or [eot]
        for _ in range(max_tokens):
            probs = next_probs(ids).cpu()
            if temperature < 0.01:
                nxt = int(probs.argmax())
            else:
                logp = torch.log(probs + 1e-12) / temperature
                v, i = torch.topk(logp, min(top_k, len(logp)))
                nxt = int(i[torch.multinomial(F.softmax(v, -1), 1, generator=gen)])
            if nxt == eot:
                break
            out.append([nxt, label(nxt), round(float(probs[nxt]), 4)])
            ids.append(nxt)
        text = S.tok.decode([t[0] for t in out])
    return jsonify(text=text, tokens=out, seconds=round(time.time() - t0, 2))


@bp.post("/api/tr/tokenize")
def api_tokenize():
    try:
        need_model()
    except RuntimeError as e:
        return jsonify(error=str(e)), 409
    text = request.json.get("text", "")[:5000]
    enc = S.tok.encode(text)
    return jsonify(tokens=[[i, label(i)] for i in enc.ids], words=len(text.split()))
