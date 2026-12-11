import json
import os
import random
import re
import threading
import time
from pathlib import Path

import torch
from flask import Blueprint, jsonify, request

import importlib.util

AVAILABLE = all(importlib.util.find_spec(m) for m in ("transformers", "peft"))
IMPORT_ERROR = "" if AVAILABLE else "transformers veya peft bulunamadı"

ROOT = Path(__file__).parent
ADAPTERS_DIR = ROOT / "lora"
SUGGESTED = [
    {"id": "HuggingFaceTB/SmolLM2-135M-Instruct", "note": "135M · en hızlı · Türkçesi zayıf"},
    {"id": "ytu-ce-cosmos/turkish-gpt2", "note": "124M · Türkçe · sohbet modeli değil, sadece metin devam ettirir"},
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "note": "494M · Türkçe bilir · CPU'da yavaş, GPU'da hızlı"},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "note": "1,5 milyar · GPU önerilir"},
]
RUNS_DIR = ROOT / "runs"
TARGETS = {"attention": None, "all": "all-linear"}

bp = Blueprint("lora", __name__)


def device_info():
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "name": props.name, "memory_gb": round(props.total_memory / 2**30, 1)}
    if torch.backends.mps.is_available():
        return {"device": "mps", "name": "Apple GPU (MPS)", "memory_gb": None}
    return {"device": "cpu", "name": f"CPU · {os.cpu_count()} çekirdek", "memory_gb": None}


class Studio:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.status, self.message = "empty", ""
        self.repo_id = self.adapter = None
        self.model = self.tokenizer = self.optimizer = None
        self.settings, self.info = {}, {}
        self.pairs, self.losses, self.norms = [], [], None
        self.step = self.steps = 0
        self.stop_flag = False
        self.started = 0.0


S = Studio()


def threads_for_work():
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))


def threads_for_ui():
    torch.set_num_threads(1)


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def local_runs():
    items = []
    for ck in sorted(RUNS_DIR.glob("*/ckpt.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        cfg_file = ck.parent / "config.json"
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        cfg = cfg.get("model", cfg)
        chat = (ck.parent / "tokenizer.json").exists()
        size = f"{cfg['params'] / 1e6:.0f}M · " if cfg.get("params") else ""
        note = "senin Türkçe modelin · " + size + ("sohbet (SFT) modeli" if chat else "sadece ön eğitimli, metin devam ettirir")
        items.append({"id": f"runs/{ck.parent.name}", "note": note, "local": True})
    return items


def resolve_base(repo_id):
    if not repo_id.startswith("runs/"):
        return repo_id
    from pretrain.export_hf import export, is_fresh
    run = RUNS_DIR / repo_id.split("/", 1)[1]
    out = run / "hf"
    if not is_fresh(run, out):
        S.message = f"{repo_id} Hugging Face (Llama) biçimine çevriliyor…"
        export(run, out)
    return str(out)


def load_base(repo_id):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype).to(device())
    return tok, model


def lora_modules(model):
    return [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})]


def describe(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mods = lora_modules(model)
    names = sorted({n.split(".")[-1] for n, _ in mods})
    example = None
    if mods:
        m = mods[0][1]
        a, b = m.lora_A["default"].weight, m.lora_B["default"].weight
        example = {"name": mods[0][0][mods[0][0].find("layers."):] if "layers." in mods[0][0] else mods[0][0].replace("base_model.model.", ""), "d_in": a.shape[1], "d_out": b.shape[0], "r": a.shape[0],
                   "full": a.shape[1] * b.shape[0], "lora": a.numel() + b.numel()}
    return {"total": total, "trainable": trainable, "modules": names, "n_modules": len(mods), "example": example,
            "layers": model.config.num_hidden_layers, "model_type": model.config.model_type}


def lora_norms(model):
    rows = {}
    for name, m in lora_modules(model):
        idx = next((int(x) for x in name.split(".") if x.isdigit()), 0)
        a, b = m.lora_A["default"].weight.detach().float(), m.lora_B["default"].weight.detach().float()
        scale = m.scaling["default"]
        rows.setdefault(idx, {})[name.split(".")[-1]] = float((b @ a).norm() * scale)
    names = sorted({k for r in rows.values() for k in r})
    return {"modules": names, "layers": [[rows[i].get(n, 0.0) for n in names] for i in sorted(rows)]}


def prompt_text(q):
    tok = S.tokenizer
    if tok.chat_template:
        return tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
    return f"Soru: {q}\nCevap:"


def answer_text(a):
    return a if S.tokenizer.chat_template else " " + a


def encode_pair(q, a):
    tok = S.tokenizer
    p = tok(prompt_text(q), add_special_tokens=not tok.chat_template)["input_ids"]
    ans = tok(answer_text(a), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return p, ans


def batch_of(examples):
    tok = S.tokenizer
    seqs = [encode_pair(q, a) for q, a in examples]
    width = max(len(p) + len(a) for p, a in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id)
    labels = torch.full((len(seqs), width), -100)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, (p, a) in enumerate(seqs):
        n = len(p) + len(a)
        ids[i, :n] = torch.tensor(p + a)
        labels[i, len(p):n] = torch.tensor(a)
        mask[i, :n] = 1
    return ids.to(device()), labels.to(device()), mask.to(device())


def train_step(examples):
    ids, labels, mask = batch_of(examples)
    S.model.train()
    loss = S.model(input_ids=ids, attention_mask=mask, labels=labels).loss
    S.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in S.model.parameters() if p.requires_grad], 1.0)
    S.optimizer.step()
    S.model.eval()
    return loss.item()


def make_optimizer(lr):
    S.optimizer = torch.optim.AdamW([p for p in S.model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)


@torch.no_grad()
def answer_prob(q, a):
    ids, labels, mask = batch_of([(q, a)])
    logits = S.model(input_ids=ids, attention_mask=mask).logits[0, :-1].float()
    target = labels[0, 1:]
    keep = target != -100
    logp = torch.log_softmax(logits[keep], -1).gather(1, target[keep][:, None]).squeeze(1)
    return float(logp.mean().exp())


@torch.no_grad()
def generate_one(q, temperature, max_new_tokens, base=False):
    tok = S.tokenizer
    enc = tok(prompt_text(q), return_tensors="pt", add_special_tokens=not tok.chat_template).to(device())
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    kw.update(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else kw.update(do_sample=False)
    if base:
        with S.model.disable_adapter():
            out = S.model.generate(**enc, **kw)
    else:
        out = S.model.generate(**enc, **kw)
    text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.split("\nSoru:")[0].strip() if not tok.chat_template else text.strip()


@torch.no_grad()
def next_tokens(q, k=10):
    tok = S.tokenizer
    enc = tok(prompt_text(q), return_tensors="pt", add_special_tokens=not tok.chat_template).to(device())
    probs = torch.softmax(S.model(**enc).logits[0, -1].float(), -1)
    top = torch.topk(probs, k)
    return [{"token": tok.decode([int(i)]), "p": float(p)} for p, i in zip(top.values, top.indices)]


def busy():
    return S.status in ("loading", "training") or getattr(S, "examining", False)


def load_job(repo_id, r, alpha, targets, adapter_path=None):
    try:
        from peft import LoraConfig, PeftModel, get_peft_model
        threads_for_work()
        S.message = f"{repo_id} indiriliyor ve yükleniyor… (ilk seferde birkaç dakika sürebilir)"
        tok, base = load_base(resolve_base(repo_id))
        S.tokenizer = tok
        if adapter_path:
            model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
        else:
            # small local models cannot sharpen their outputs while the final norm is frozen
            extra = ["norm"] if repo_id.startswith("runs/") else None
            cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGETS[targets],
                             modules_to_save=extra, task_type="CAUSAL_LM")
            model = get_peft_model(base, cfg)
        model.eval()
        with S.lock:
            S.model, S.repo_id = model, repo_id
            S.info = describe(model)
            S.norms = lora_norms(model)
            S.status, S.message = "ready", "Model hazır."
    except Exception as e:
        S.status, S.message = "error", f"Yüklenemedi: {e}"
    finally:
        threads_for_ui()


def train_job(steps, lr, batch_size):
    try:
        threads_for_work()
        make_optimizer(lr)
        rng = random.Random()
        for i in range(steps):
            if S.stop_flag:
                break
            loss = train_step(rng.sample(S.pairs, min(batch_size, len(S.pairs))))
            with S.lock:
                S.step = i + 1
                S.losses.append(loss)
                if i % 5 == 0 or i == steps - 1:
                    S.norms = lora_norms(S.model)
        S.norms = lora_norms(S.model)
        S.status, S.message = "ready", f"Eğitim bitti: {S.step} adım, {time.time() - S.started:.0f} sn."
    except Exception as e:
        S.status, S.message = "error", f"Eğitim hatası: {e}"
    finally:
        threads_for_ui()


def guard(need_model=True):
    if not AVAILABLE:
        return jsonify(error=f"transformers/peft kurulu değil: pip install -r requirements.txt ({IMPORT_ERROR})"), 400
    if busy():
        return jsonify(error="Şu an meşgul, işlem bitince tekrar dene."), 409
    if need_model and S.model is None:
        return jsonify(error="Önce bir model yükle."), 400
    return None


@bp.get("/api/lora/status")
def status():
    adapters = []
    if ADAPTERS_DIR.exists():
        for d in sorted(ADAPTERS_DIR.iterdir()):
            meta = d / "kai.json"
            if meta.exists():
                adapters.append(json.loads(meta.read_text(encoding="utf-8")))
    return jsonify(available=AVAILABLE, error=IMPORT_ERROR, suggested=local_runs() + SUGGESTED, device=device_info(), adapters=adapters)


@bp.post("/api/lora/load")
def load():
    if (g := guard(need_model=False)):
        return g
    body = request.json
    repo_id = body.get("repo_id", "").strip()
    if repo_id.startswith("runs/") and not (RUNS_DIR / repo_id[5:] / "ckpt.pt").exists():
        return jsonify(error="Bu eğitim klasöründe ckpt.pt yok."), 404
    if not re.fullmatch(r"[\w.\-]+/[\w.\-]+", repo_id):
        return jsonify(error="Model adı kullanici/model biçiminde olmalı."), 400
    r, alpha = int(body.get("r", 8)), int(body.get("alpha", 16))
    targets = body.get("targets") if body.get("targets") in TARGETS else "attention"
    S.reset()
    S.status, S.settings = "loading", {"r": r, "alpha": alpha, "targets": targets}
    threading.Thread(target=load_job, args=(repo_id, r, alpha, targets), daemon=True).start()
    return jsonify(ok=True)


@bp.get("/api/lora/state")
def state():
    with S.lock:
        losses = S.losses
        step = max(1, len(losses) // 300)
        points = [[i, sum(losses[i:i + step]) / len(losses[i:i + step])] for i in range(0, len(losses), step)]
        return jsonify(status=S.status, message=S.message, repo_id=S.repo_id, adapter=S.adapter, settings=S.settings,
                       info=S.info, norms=S.norms, losses=points, step=S.step, steps=S.steps, pairs=len(S.pairs),
                       elapsed=time.time() - S.started if S.status == "training" else None)


@bp.post("/api/lora/train")
def train():
    if (g := guard()):
        return g
    body = request.json
    pairs = [(q.strip(), a.strip()) for q, a in body.get("pairs", []) if q.strip() and a.strip()]
    if not pairs:
        return jsonify(error="Eğitim için en az bir soru-cevap gerekli."), 400
    S.pairs = pairs
    S.steps, S.step, S.stop_flag, S.started = int(body.get("steps", 60)), 0, False, time.time()
    S.status, S.message = "training", "Eğitiliyor…"
    threading.Thread(target=train_job, args=(S.steps, float(body.get("lr", 5e-4)), int(body.get("batch_size", 4))),
                     daemon=True).start()
    return jsonify(ok=True)


@bp.post("/api/lora/stop")
def stop():
    S.stop_flag = True
    return jsonify(ok=True)


@bp.post("/api/lora/generate")
def generate():
    if (g := guard()):
        return g
    body = request.json
    q = body.get("prompt", "").strip()
    if not q:
        return jsonify(error="Bir soru yaz."), 400
    n, temp, max_new = int(body.get("n", 3)), float(body.get("temperature", 0.8)), int(body.get("max_tokens", 60))
    threads_for_work()
    try:
        base = generate_one(q, 0, max_new, base=True)
        seen, cands = set(), []
        for attempt in range(n * 2):
            t = 0 if attempt == 0 else temp + 0.2 * (attempt // 2)
            text = generate_one(q, t, max_new)
            if text and text not in seen:
                seen.add(text)
                cands.append({"text": text, "temperature": t, "p": answer_prob(q, text)})
            if len(cands) == n:
                break
        return jsonify(base=base, candidates=cands, next=next_tokens(q))
    finally:
        threads_for_ui()


@bp.post("/api/lora/learn")
def learn():
    if (g := guard()):
        return g
    body = request.json
    q, a = body.get("prompt", "").strip(), body.get("answer", "").strip()
    if not q or not a:
        return jsonify(error="Soru ve cevap gerekli."), 400
    threads_for_work()
    try:
        before = answer_prob(q, a)
        if S.optimizer is None:
            make_optimizer(2e-3 if (S.repo_id or "").startswith("runs/") else 5e-4)
        rng = random.Random()
        for _ in range(int(body.get("steps", 12))):
            replay = rng.sample(S.pairs, min(3, len(S.pairs))) if S.pairs else []
            S.losses.append(train_step([(q, a)] + replay))
        S.pairs.append((q, a))
        S.norms = lora_norms(S.model)
        return jsonify(before=before, after=answer_prob(q, a), answer=generate_one(q, 0, 60))
    finally:
        threads_for_ui()


def safe_name(name):
    return re.sub(r"[^\w\-]+", "-", name.strip()).strip("-")[:60] or "lora"


@bp.post("/api/lora/save")
def save():
    if (g := guard()):
        return g
    name = safe_name(request.json.get("name", ""))
    path = ADAPTERS_DIR / name
    S.model.save_pretrained(path)
    meta = {"name": name, "base": S.repo_id, "settings": S.settings, "steps": len(S.losses), "pairs": len(S.pairs),
            "trainable": S.info.get("trainable"), "saved_at": time.strftime("%Y-%m-%d %H:%M"),
            "size_kb": round(sum(f.stat().st_size for f in path.iterdir()) / 1024)}
    (path / "kai.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (path / "pairs.json").write_text(json.dumps(S.pairs, ensure_ascii=False), encoding="utf-8")
    S.adapter = name
    return jsonify(meta)


@bp.post("/api/lora/merge")
def merge():
    if (g := guard()):
        return g
    if not (S.repo_id or "").startswith("runs/"):
        return jsonify(error="Yamayı modele gömmek sadece kendi Türkçe modellerinde (runs/…) var."), 400
    import copy
    import shutil
    from model import GPT, GPTConfig
    from pretrain.export_hf import import_state
    base_name = S.repo_id.split("/", 1)[1]
    overwrite = bool(request.json.get("overwrite"))
    name = base_name if overwrite else safe_name(request.json.get("name") or f"{base_name}-{S.adapter or 'lora'}")
    src, dst = RUNS_DIR / base_name, RUNS_DIR / name
    if not overwrite and dst.exists():
        return jsonify(error=f"runs/{name} zaten var. Başka bir isim seç."), 409
    ck = torch.load(src / "ckpt.pt", map_location="cpu", weights_only=False)
    with S.lock:
        merged = copy.deepcopy(S.model).merge_and_unload()
    cfg = GPTConfig(**ck["config"])
    state = import_state(merged.state_dict(), cfg)
    del merged
    model = GPT(cfg)
    model.load_state_dict(state)
    dst.mkdir(parents=True, exist_ok=True)
    if overwrite:
        backup = src / "ckpt.before-lora.pt"
        if not backup.exists():
            shutil.copy2(src / "ckpt.pt", backup)
    else:
        for f in ("tokenizer.json", "config.json", "log.jsonl"):
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
    history = ck.get("lora", []) + [{"adapter": S.adapter, "pairs": len(S.pairs), "steps": len(S.losses),
                                     "settings": S.settings, "at": time.strftime("%Y-%m-%d %H:%M")}]
    torch.save({"model": model.state_dict(), "step": ck.get("step", 0), "config": cfg.to_dict(), "args": ck["args"],
                "lora": history}, dst / "ckpt.tmp")
    (dst / "ckpt.tmp").replace(dst / "ckpt.pt")
    shutil.rmtree(dst / "hf", ignore_errors=True)
    return jsonify(ok=True, run=f"runs/{name}", overwrite=overwrite)


@bp.post("/api/lora/open")
def open_adapter():
    if (g := guard(need_model=False)):
        return g
    name = safe_name(request.json.get("name", ""))
    path = ADAPTERS_DIR / name
    if not (path / "kai.json").exists():
        return jsonify(error="Adaptör bulunamadı."), 404
    meta = json.loads((path / "kai.json").read_text(encoding="utf-8"))
    S.reset()
    S.status, S.settings, S.adapter = "loading", meta.get("settings", {}), name
    pairs_file = path / "pairs.json"
    S.pairs = [tuple(p) for p in json.loads(pairs_file.read_text(encoding="utf-8"))] if pairs_file.exists() else []
    threading.Thread(target=load_job, args=(meta["base"], 0, 0, "attention", str(path)), daemon=True).start()
    return jsonify(ok=True, pairs=S.pairs)
