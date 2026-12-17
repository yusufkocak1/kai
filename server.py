import json
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_file, send_from_directory

import hf_lora
import pretrain_jobs
import pretrain_studio
import teacher
import chat_hub
import teacher_bulk
from model import GPT, GPTConfig
from tokenizer import Tokenizer

torch.set_num_threads(1)

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "checkpoints"
PRETRAINED_DIR = ROOT / "pretrained"
LAST_FILE = MODELS_DIR / "last.txt"
REQUIRED_KEYS = {"config", "model", "optimizer", "tokenizer", "data"}
MAX_TEXT_CHARS = 2_000_000

app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="")
app.register_blueprint(hf_lora.bp)
app.register_blueprint(pretrain_studio.bp)
app.register_blueprint(pretrain_jobs.bp)
app.register_blueprint(teacher.bp)
app.register_blueprint(chat_hub.bp)
app.register_blueprint(teacher_bulk.bp)


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.tokenizer = None
        self.model = None
        self.optimizer = None
        self.data = {"mode": "pairs", "pairs": [], "text": "", "use_pairs": True, "use_text": False,
                     "tokenizer": "char", "merges": 0}
        self.phases = []
        self.train_cfg = {}
        self.learned = []
        self.stream = None
        self.status = "idle"
        self.job = None
        self.step = 0
        self.steps = 0
        self.losses = []
        self.runs = []
        self.sample = ""
        self.probe = ""
        self.stop = False
        self.last_learn = None
        self.anchors = []
        self.name = "kai"


E = Engine()


def safe_name(name):
    cleaned = re.sub(r"[^\w\-]+", "-", str(name).strip()).strip("-")[:60]
    return cleaned or "kai"


def model_path(name):
    return MODELS_DIR / f"{safe_name(name)}.pt"


def read_checkpoint(path):
    try:
        ck = torch.load(path, weights_only=True)
    except Exception:
        raise ValueError("Bu dosya bir kai modeli değil ya da bozuk.")
    if not isinstance(ck, dict) or not REQUIRED_KEYS <= ck.keys():
        raise ValueError("Bu dosya bir kai modeli değil.")
    return ck


END_MARK = re.compile(r"\s*(?:<end>|⏹)\s*")


def paragraphs(text):
    out = []
    for part in re.split(r"\n\s*\n", text[:MAX_TEXT_CHARS]):
        for seg in END_MARK.split(part):
            seg = re.sub(r"\s*\n\s*", " ", seg).strip()
            if seg:
                out.append(seg)
    return out


def clean_data(raw):
    pairs = [[str(q).strip(), str(a).strip()] for q, a in raw.get("pairs", []) if str(q).strip() and str(a).strip()]
    return {
        "mode": "text" if raw.get("mode") == "text" else "pairs",
        "use_pairs": bool(raw.get("use_pairs", True)) and bool(pairs),
        "use_text": bool(raw.get("use_text", True)) and bool(str(raw.get("text", "")).strip()),
        "pairs": pairs,
        "text": str(raw.get("text", ""))[:MAX_TEXT_CHARS],
        "tokenizer": "bpe" if raw.get("tokenizer") == "bpe" else "char",
        "merges": max(0, int(raw.get("merges", 0))),
    }


def with_sources(data):
    if "use_pairs" not in data:
        data = {**data, "use_pairs": data["mode"] == "pairs", "use_text": data["mode"] == "text"}
    return data


def corpus_of(data, learned):
    data = with_sources(data)
    parts = [q + "\n" + a for q, a in data["pairs"]] if data["use_pairs"] else []
    parts += paragraphs(data["text"]) if data["use_text"] else []
    parts += [l["prompt"] + "\n" + l["answer"] for l in learned]
    return "\n".join(parts)


def encode_example(tok, mode, prompt, answer=None):
    ids = [tok.end_id] + tok.encode(prompt)
    if mode == "pairs":
        ids.append(tok.sep_id)
    if answer is not None:
        ids += tok.encode(answer) + [tok.end_id]
    return ids


def sequences_of(tok, data, learned):
    data = with_sources(data)
    seqs = [encode_example(tok, "pairs", q, a)[1:] for q, a in data["pairs"]] if data["use_pairs"] else []
    seqs += [tok.encode(p) + [tok.end_id] for p in paragraphs(data["text"])] if data["use_text"] else []
    seqs += [encode_example(tok, l["mode"], l["prompt"], l["answer"])[1:] for l in learned]
    return seqs


def build_stream(tok, data, learned, block_size):
    flat = [tok.end_id]
    for s in sequences_of(tok, data, learned):
        flat += s
    stream = torch.tensor(flat, dtype=torch.long)
    while len(stream) < block_size + 2:
        stream = torch.cat([stream, stream[1:]])
    return stream


def get_batch(stream, block_size, batch_size, gen):
    starts = torch.randint(0, len(stream) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([stream[s:s + block_size] for s in starts])
    y = torch.stack([stream[s + 1:s + block_size + 1] for s in starts])
    return x, y


ARCH_KEYS = ("block_size", "n_layer", "n_head", "n_embd", "n_kv_head", "norm", "mlp", "pos", "n_expert", "top_k")


def model_cfg_from(body, vocab_size):
    return GPTConfig(
        vocab_size=vocab_size,
        block_size=int(body.get("block_size", 32)),
        n_layer=int(body.get("n_layer", 2)),
        n_head=int(body.get("n_head", 4)),
        n_embd=int(body.get("n_embd", 32)),
        n_kv_head=int(body.get("n_kv_head", 0)),
        norm="rms" if body.get("norm") == "rms" else "layer",
        mlp="swiglu" if body.get("mlp") == "swiglu" else "gelu",
        pos="rope" if body.get("pos") == "rope" else "learned",
        n_expert=int(body.get("n_expert", 0)),
        top_k=int(body.get("top_k", 2)),
    )


def downsample(losses, n=400):
    if len(losses) <= n:
        return [[i + 1, round(v, 4)] for i, v in enumerate(losses)]
    chunk = len(losses) / n
    out = []
    for i in range(n):
        a, b = int(i * chunk), max(int((i + 1) * chunk), int(i * chunk) + 1)
        out.append([b, round(sum(losses[a:b]) / (b - a), 4)])
    return out


def tokens_of(tok, ids):
    return [[int(i), tok.vocab[i]] for i in ids]


def chat_of(body=None):
    chat = (body or {}).get("chat")
    if chat in ("pairs", "text"):
        return chat
    return "pairs" if with_sources(E.data)["use_pairs"] else "text"


def prompt_ids(prompt, chat=None):
    return encode_example(E.tokenizer, chat or chat_of(), prompt)


def greedy(ids, max_tokens=160):
    ids = list(ids)
    start = len(ids)
    for _ in range(max_tokens):
        with E.lock:
            nxt = int(E.model.next_token_probs(ids).argmax())
        if nxt == E.tokenizer.end_id:
            break
        ids.append(nxt)
    return E.tokenizer.decode(ids[start:])


def sample_answer(ids, temperature, max_tokens, gen):
    ids = list(ids)
    out, confidences = [], []
    for _ in range(max_tokens):
        with E.lock:
            probs = E.model.next_token_probs(ids)
        if temperature <= 0.01:
            nxt = int(probs.argmax())
        else:
            p = probs ** (1 / temperature)
            nxt = int(torch.multinomial(p / p.sum(), 1, generator=gen))
        confidences.append(float(probs[nxt]))
        if nxt == E.tokenizer.end_id:
            break
        out.append(nxt)
        ids.append(nxt)
    return out, confidences


@torch.no_grad()
def answer_probability(prompt, answer, chat):
    tok = E.tokenizer
    ctx = prompt_ids(prompt, chat)
    target = tok.encode(answer) + [tok.end_id]
    total = 0.0
    for t in target:
        with E.lock:
            total += float(torch.log(E.model.next_token_probs(ctx)[t] + 1e-12))
        ctx = ctx + [t]
    return round(float(torch.exp(torch.tensor(total / len(target)))), 4)


def model_meta():
    m = E.model
    return {
        "name": E.name,
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "steps": len(E.losses),
        "params": m.num_params(),
        "active_params": m.active_params(),
        "config": m.cfg.to_dict(),
        "learned": len(E.learned),
        "vocab": len(E.tokenizer),
    }


def save_checkpoint():
    MODELS_DIR.mkdir(exist_ok=True)
    meta = model_meta()
    with E.lock:
        torch.save({
            "meta": meta,
            "config": E.model.cfg.to_dict(),
            "model": E.model.state_dict(),
            "optimizer": E.optimizer.state_dict(),
            "tokenizer": E.tokenizer.to_dict(),
            "data": E.data,
            "train_cfg": E.train_cfg,
            "learned": E.learned,
            "losses": E.losses[-20000:],
            "runs": E.runs,
            "phases": E.phases,
            "anchors": E.anchors,
        }, model_path(E.name))
    model_path(E.name).with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    LAST_FILE.write_text(E.name, encoding="utf-8")


def load_checkpoint(path, name):
    ck = read_checkpoint(path)
    tokenizer = Tokenizer.from_dict(ck["tokenizer"])
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    optimizer.load_state_dict(ck["optimizer"])
    with E.lock:
        E.tokenizer, E.model, E.optimizer = tokenizer, model, optimizer
        E.data, E.train_cfg, E.learned = ck["data"], ck.get("train_cfg", {}), ck.get("learned", [])
        E.losses, E.runs, E.phases = ck.get("losses", []), ck.get("runs", []), ck.get("phases", [])
        E.anchors = ck.get("anchors", [])
        E.name = safe_name(name)
        E.last_learn, E.step, E.steps = None, 0, 0
    E.stream = build_stream(E.tokenizer, E.data, E.learned, E.model.cfg.block_size)
    E.probe = probe_of(E.data)
    E.sample = greedy(prompt_ids(E.probe)) if E.probe else ""
    E.status = "ready"
    LAST_FILE.parent.mkdir(exist_ok=True)
    LAST_FILE.write_text(E.name, encoding="utf-8")


def install_pretrained():
    MODELS_DIR.mkdir(exist_ok=True)
    for src in sorted(PRETRAINED_DIR.glob("*.pt")):
        for f in (src, src.with_suffix(".json")):
            if f.exists() and not (MODELS_DIR / f.name).exists():
                shutil.copy(f, MODELS_DIR / f.name)
                print(f"Hazır model eklendi: {f.name}")


def load_last_model():
    if not MODELS_DIR.exists():
        return
    name = LAST_FILE.read_text(encoding="utf-8").strip() if LAST_FILE.exists() else ""
    path = model_path(name) if name else None
    if not path or not path.exists():
        candidates = sorted(MODELS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            return
        path = candidates[0]
    load_checkpoint(path, path.stem)
    print(f"Kayıtlı model yüklendi: {path.name}")


def probe_of(data):
    data = with_sources(data)
    if data["use_pairs"] and data["pairs"]:
        return data["pairs"][0][0]
    paras = paragraphs(data["text"])
    return paras[0][:24] if paras else ""


def run_job(steps, lr, batch_size, delay_ms, focus=None, until=None):
    gen = torch.Generator().manual_seed(int(time.time()))
    block = E.model.cfg.block_size
    for g in E.optimizer.param_groups:
        g["lr"] = lr
    every = max(1, steps // 60)
    try:
        for step in range(1, steps + 1):
            if E.stop:
                break
            xb, yb = get_batch(E.stream, block, batch_size, gen)
            with E.lock:
                E.model.train()
                _, loss = E.model(xb, yb)
                ce = float(E.model.last_ce)
                if focus is not None:
                    loss = loss + focus(E.model)
                E.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(E.model.parameters(), 1.0)
                E.optimizer.step()
                E.model.eval()
            E.losses.append(ce)
            E.step = step
            if until is not None and step % 3 == 0 and until():
                break
            if step == 1 or step % every == 0:
                E.sample = greedy(prompt_ids(E.probe))
            if delay_ms:
                time.sleep(delay_ms / 1000)
        E.sample = greedy(prompt_ids(E.probe))
        if E.job == "learn" and E.last_learn:
            finish_learn(E.last_learn)
        save_checkpoint()
    except Exception as e:
        E.sample = f"HATA: {e}"
        raise
    finally:
        E.status = "ready"


def start_job(kind, steps, lr, batch_size, delay_ms, focus=None, label=None, until=None):
    E.phases = (E.phases + [[len(E.losses), label or kind]])[-30:]
    E.status, E.job, E.step, E.steps, E.stop = "training", kind, 0, steps, False
    threading.Thread(target=run_job, args=(steps, lr, batch_size, delay_ms, focus, until), daemon=True).start()


def serialize_trace(ids, chosen=None):
    tok = E.tokenizer
    ctx = ids[-E.model.cfg.block_size:]
    with E.lock:
        tr = E.model.trace(ctx)
    probs = tr.pop("probs")
    if chosen is None:
        chosen = int(probs.argmax())
    r3 = lambda xs: [round(v, 3) for v in xs]
    tr["embedding"] = r3(tr["embedding"])
    for layer in tr["layers"]:
        layer["mlp"] = r3(layer["mlp"])
        layer["residual"] = r3(layer["residual"])
        layer["attention"] = [r3(h) for h in layer["attention"]]
    tr["outputs"] = [[int(i), tok.vocab[i], round(float(probs[i]), 4)] for i in tr.pop("top")]
    tr["context"] = tokens_of(tok, ctx)
    tr["chosen"] = [int(chosen), tok.vocab[chosen], round(float(probs[chosen]), 4)]
    return tr


def unknown_chars(text):
    known = set(E.tokenizer.vocab)
    return sorted({c for c in text if c not in known})


def need_model():
    if E.model is None:
        return jsonify(error="Önce modeli eğit."), 409
    return None


@app.get("/")
def index():
    return send_from_directory(ROOT / "static", "index.html")


@app.get("/api/sample/<name>")
def api_sample(name):
    path = ROOT / "data" / f"{Path(name).name}.txt"
    if not path.exists():
        return jsonify(error="bulunamadı"), 404
    return jsonify(text=path.read_text(encoding="utf-8"))


@app.get("/api/session")
def api_session():
    return jsonify(
        data=E.data,
        train_cfg=E.train_cfg,
        config=None if E.model is None else E.model.cfg.to_dict(),
        learned=E.learned,
    )


@app.post("/api/prepare")
def api_prepare():
    body = request.json
    data = clean_data(body)
    block = int(body.get("block_size", 32))
    corpus = corpus_of(data, [])
    if not corpus.strip():
        return jsonify(error="Veri boş."), 400
    tok = Tokenizer.train(corpus, data["merges"] if data["tokenizer"] == "bpe" else 0)
    seqs = sequences_of(tok, data, [])
    stream = build_stream(tok, data, [], block)
    preview, budget = [], 260
    for s in seqs:
        preview.append(tokens_of(tok, s[:budget]))
        budget -= len(s)
        if budget <= 0:
            break
    window = stream[:block + 1].tolist()
    arch = model_cfg_from(body, len(tok))
    error = arch.validate()
    params = active = None
    if not error:
        probe_model = GPT(arch)
        params, active = probe_model.num_params(), probe_model.active_params()
    return jsonify(
        params=params,
        active_params=active,
        arch_error=error,
        chars=len(corpus),
        tokens=int(sum(len(s) for s in seqs)),
        vocab_size=len(tok),
        merges=len(tok.merges),
        sequences=preview,
        window_x=tokens_of(tok, window[:-1]),
        window_y=tokens_of(tok, window[1:]),
        learned_tokens=[t for t in tok.vocab[3:] if len(t) > 1][:200],
    )


@app.post("/api/train")
def api_train():
    if E.status == "training":
        return jsonify(error="Zaten eğitiliyor."), 409
    body = request.json
    data = clean_data(body)
    arch = model_cfg_from(body, 0)
    if error := arch.validate():
        return jsonify(error=error), 400
    train_cfg = {k: body.get(k) for k in ("lr", "steps", "batch_size", "delay_ms")}
    reset = bool(body.get("reset")) or E.model is None
    context_note = ""
    if not reset:
        current, wanted = E.model.cfg.to_dict(), arch.to_dict()
        changed = [k for k in ARCH_KEYS if current[k] != wanted[k]]
        if changed == ["block_size"] and current["pos"] == "rope":
            with E.lock:
                E.model.set_block_size(wanted["block_size"])
            context_note = f" · bağlam {current['block_size']}→{wanted['block_size']}"
        elif changed == ["block_size"]:
            return jsonify(error="Bağlamı sonradan değiştirmek sadece RoPE kullanan modellerde olur. Öğrenilen pozisyonda her sıra için ayrı bir vektör ezberlendiği için yeni sıralar boş kalır; 'Sıfırdan eğit' gerekiyor."), 400
        elif changed:
            return jsonify(error="Model mimarisini değiştirdin. Bunun için 'Sıfırdan eğit' gerekiyor."), 400
    if not corpus_of(data, []).strip():
        return jsonify(error="Veri boş. Önce birkaç örnek ya da biraz metin gir, ve eğitimde kullanılacak kaynağı işaretle."), 400

    if reset:
        E.learned = []
        merges = data["merges"] if data["tokenizer"] == "bpe" else 0
        E.tokenizer = Tokenizer.train(corpus_of(data, []), merges)
        if E.model is not None and E.losses:
            E.runs = (E.runs + [{"config": E.model.cfg.to_dict(), "points": downsample(E.losses, 300)}])[-4:]
        arch.vocab_size = len(E.tokenizer)
        E.model = GPT(arch)
        E.model.eval()
        E.optimizer = torch.optim.AdamW(E.model.parameters(), lr=3e-3, weight_decay=0.01)
        E.losses = []
        E.phases = []
    added = []
    if not reset:
        needed = sorted({c for c in corpus_of(data, E.learned) if c not in E.tokenizer.stoi})
        if needed:
            added = E.tokenizer.add_tokens(needed)
            with E.lock:
                E.model.resize_vocab(len(E.tokenizer))
                E.optimizer = torch.optim.AdamW(E.model.parameters(), lr=3e-3, weight_decay=0.01)
    E.data, E.train_cfg = data, train_cfg
    E.stream = build_stream(E.tokenizer, data, E.learned, arch.block_size)
    E.probe = probe_of(data)
    E.last_learn = None
    label = " + ".join(n for n, on in (("soru-cevap", data["use_pairs"]), ("metin", data["use_text"])) if on) + context_note
    start_job("train", int(train_cfg["steps"] or 800), float(train_cfg["lr"] or 3e-3),
              int(train_cfg["batch_size"] or 32), float(train_cfg["delay_ms"] or 0), label=label)
    return jsonify(ok=True, params=E.model.num_params(), active_params=E.model.active_params(),
                   added=added, vocab_size=len(E.tokenizer), continued=not reset)


@app.post("/api/stop")
def api_stop():
    E.stop = True
    return jsonify(ok=True)


@app.get("/api/state")
def api_state():
    m = E.model
    return jsonify(
        status=E.status,
        name=E.name,
        job=E.job,
        step=E.step,
        steps=E.steps,
        losses=downsample(E.losses),
        runs=E.runs,
        total_steps=len(E.losses),
        sample=E.sample,
        probe=E.probe,
        mode=E.data["mode"],
        chat=chat_of(),
        phases=E.phases,
        config=None if m is None else m.cfg.to_dict(),
        params=None if m is None else m.num_params(),
        active_params=None if m is None else m.active_params(),
        learned=len(E.learned),
        last_learn=E.last_learn,
        anchors=E.anchors,
    )


@app.post("/api/predict")
def api_predict():
    if err := need_model():
        return err
    prompt = request.json.get("prompt", "")
    tr = serialize_trace(prompt_ids(prompt, chat_of(request.json)))
    tr["unknown"] = unknown_chars(prompt)
    tr["prompt_tokens"] = tokens_of(E.tokenizer, E.tokenizer.encode(prompt))
    return jsonify(tr)


@app.post("/api/generate")
def api_generate():
    if err := need_model():
        return err
    body = request.json
    prompt = body.get("prompt", "")
    n = min(5, int(body.get("n", 3)))
    temperature = float(body.get("temperature", 0.8))
    max_tokens = int(body.get("max_tokens", 160))
    gen = torch.Generator().manual_seed(int(time.time() * 1000) % 2**31)
    base = prompt_ids(prompt, chat_of(body))
    remember_anchor(prompt, chat_of(body))
    candidates, seen = [], set()
    for attempt in range(n * 5):
        t = 0.0 if attempt == 0 else temperature + 0.2 * (attempt // 2)
        ids, conf = sample_answer(base, t, max_tokens, gen)
        text = E.tokenizer.decode(ids)
        if text in seen:
            continue
        seen.add(text)
        candidates.append({
            "text": text,
            "tokens": tokens_of(E.tokenizer, ids),
            "confidence": round(sum(conf) / max(1, len(conf)), 3),
            "greedy": t == 0.0,
            "temperature": round(t, 2),
        })
        if len(candidates) == n:
            break
    return jsonify(candidates=candidates, unknown=unknown_chars(prompt))


@app.post("/api/replay")
def api_replay():
    if err := need_model():
        return err
    body = request.json
    ids = prompt_ids(body.get("prompt", ""), chat_of(body))
    answer = [int(i) for i in body.get("ids", [])] + [E.tokenizer.end_id]
    steps = []
    for t in answer:
        steps.append(serialize_trace(ids, chosen=t))
        ids = ids + [t]
    return jsonify(steps=steps)


MAX_ANCHORS = 30
ANCHOR_WEIGHT = 2.0


def remember_anchor(prompt, chat):
    prompt = prompt.strip()
    if not prompt:
        return
    E.anchors = [a for a in E.anchors if not (a["prompt"] == prompt and a["chat"] == chat)]
    E.anchors = ([{"prompt": prompt, "chat": chat}] + E.anchors)[:MAX_ANCHORS]


def windows_of(seq, block):
    if len(seq) <= block + 1:
        return [seq]
    starts = list(range(0, len(seq) - block, max(1, block // 2))) + [len(seq) - block - 1]
    return [seq[s:s + block + 1] for s in sorted(set(starts))]


def weighted_examples(items):
    """items: (prompt, answer, mode, weight). Loss is weight × sequence NLL, so answers of one
    question settle at probabilities proportional to their weights."""
    block = E.model.cfg.block_size
    rows, weights, lengths = [], [], []
    for prompt, answer, mode, weight in items:
        wins = windows_of(encode_example(E.tokenizer, mode, prompt, answer), block)
        lengths.append(sum(len(w) - 1 for w in wins))
        for w in wins:
            rows.append(w)
            weights.append(weight)
    scale = sum(lengths) / len(lengths)
    weights = [w / scale for w in weights]
    width = max(len(r) for r in rows) - 1
    xs = torch.full((len(rows), width), E.tokenizer.end_id)
    ys = torch.full((len(rows), width), -1)
    for i, r in enumerate(rows):
        xs[i, :len(r) - 1] = torch.tensor(r[:-1])
        ys[i, :len(r) - 1] = torch.tensor(r[1:])
    return xs, ys, torch.tensor(weights)


def greedy_ids(ids, max_tokens=48):
    ids, out = list(ids), []
    for _ in range(max_tokens):
        nxt = int(E.model.next_token_probs(ids).argmax())
        if nxt == E.tokenizer.end_id:
            break
        out.append(nxt)
        ids.append(nxt)
    return out


@torch.no_grad()
def anchor_targets(exclude):
    """Snapshot the current answer distribution of every protected question."""
    block = E.model.cfg.block_size
    rows, report = [], []
    for a in E.anchors:
        if (a["prompt"], a["chat"]) in exclude:
            continue
        ids = prompt_ids(a["prompt"], a["chat"])
        if len(ids) >= block - 2:
            continue
        answer = greedy_ids(ids)[:block - len(ids) - 1]
        seq = ids + answer + [E.tokenizer.end_id]
        rows.append((seq, len(ids)))
        report.append({"prompt": a["prompt"], "chat": a["chat"], "before": E.tokenizer.decode(answer)})
    if not rows:
        return None, report
    width = max(len(r) for r, _ in rows) - 1
    xs = torch.full((len(rows), width), E.tokenizer.end_id)
    mask = torch.zeros(len(rows), width)
    for i, (seq, start) in enumerate(rows):
        xs[i, :len(seq) - 1] = torch.tensor(seq[:-1])
        mask[i, start - 1:len(seq) - 1] = 1
    logits, _ = E.model(xs)
    return (xs, mask, F.log_softmax(logits, -1)), report


def make_focus(items, anchors):
    xs, ys, weights = weighted_examples(items)

    def focus(model):
        logits, _ = model(xs)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys.reshape(-1), ignore_index=-1, reduction="none")
        loss = (ce.view(ys.shape) * weights[:, None]).sum()
        if anchors is not None:
            axs, mask, old = anchors
            new = F.log_softmax(model(axs)[0], -1)
            kl = (old.exp() * (old - new)).sum(-1)
            loss = loss + ANCHOR_WEIGHT * (kl * mask).sum() / mask.sum()
        return loss

    return focus


@torch.no_grad()
def sequence_logprob(prompt, answer, chat):
    seq = encode_example(E.tokenizer, chat, prompt, answer)[-(E.model.cfg.block_size + 1):]
    start = len(seq) - len(E.tokenizer.encode(answer)) - 1
    logits, _ = E.model(torch.tensor([seq[:-1]]))
    logp = F.log_softmax(logits[0], -1)
    return float(sum(logp[i - 1, seq[i]] for i in range(max(1, start), len(seq))))


def share_of(prompt, a, b, chat):
    la, lb = sequence_logprob(prompt, a, chat), sequence_logprob(prompt, b, chat)
    return round(float(torch.sigmoid(torch.tensor(la - lb))), 4)


def finish_learn(r):
    with E.lock:
        if r["kind"] == "prefer":
            r["share_after"] = share_of(r["prompt"], r["answers"][0], r["answers"][1], r["chat"])
        for a in r["anchors"]:
            a["after"] = E.tokenizer.decode(greedy_ids(prompt_ids(a["prompt"], a["chat"])))
    if r["kind"] == "learn":
        r["after"] = answer_probability(r["prompt"], r["answer"], r["chat"])
    r["new_answer"] = greedy(prompt_ids(r["prompt"], r["chat"]))
    r["steps_used"] = E.step
    r["done"] = True


def rehearsal_items(exclude):
    return [(l["prompt"], l["answer"], l["mode"], l.get("weight", 1.0))
            for l in E.learned if (l["prompt"], l["mode"]) not in exclude]


def check_learnable(prompt, answers):
    if not prompt or not all(answers):
        return "Soru ve cevap boş olamaz."
    unknown = unknown_chars(prompt + "".join(answers))
    if unknown:
        return f"Sözlükte olmayan karakterler var: {' '.join(unknown)}. Bunları içeren bir metinle 'Eğitime devam' dersen sözlüğe eklenirler."
    return None


@app.post("/api/learn")
def api_learn():
    if err := need_model():
        return err
    if E.status == "training":
        return jsonify(error="Model şu an eğitiliyor, biraz bekle."), 409
    body = request.json
    prompt, answer = body.get("prompt", "").strip(), body.get("answer", "").strip()
    if error := check_learnable(prompt, [answer]):
        return jsonify(error=error), 400
    steps = int(body.get("steps", 60))
    mode = chat_of(body)
    key = {(prompt, mode)}
    with E.lock:
        anchors, report = anchor_targets(key) if body.get("protect", True) else (None, [])
    items = [(prompt, answer, mode, 1.0)] + rehearsal_items(key)
    E.learned = [l for l in E.learned if (l["prompt"], l["mode"]) not in key]
    E.learned.append({"prompt": prompt, "answer": answer, "mode": mode})
    E.stream = build_stream(E.tokenizer, E.data, E.learned, E.model.cfg.block_size)
    block = E.model.cfg.block_size
    seq = encode_example(E.tokenizer, mode, prompt, answer)
    E.last_learn = {"kind": "learn", "prompt": prompt, "answer": answer, "chat": mode, "tokens": len(seq) - 1,
                    "block": block, "before": answer_probability(prompt, answer, mode), "anchors": report,
                    "rehearsed": len(items) - 1, "done": False}
    batch = int(E.train_cfg.get("batch_size") or 32)
    start_job("learn", steps, float(body.get("lr", 2e-3)), batch, float(body.get("delay_ms", 15)),
              make_focus(items, anchors), label="sohbet")
    return jsonify(ok=True, before=E.last_learn["before"])


@app.post("/api/prefer")
def api_prefer():
    if err := need_model():
        return err
    if E.status == "training":
        return jsonify(error="Model şu an eğitiliyor, biraz bekle."), 409
    body = request.json
    prompt = body.get("prompt", "").strip()
    answers = [str(a).strip() for a in body.get("answers", [])][:2]
    if len(answers) != 2 or answers[0] == answers[1]:
        return jsonify(error="Karşılaştırmak için iki farklı cevap gerekiyor."), 400
    if error := check_learnable(prompt, answers):
        return jsonify(error=error), 400
    target = min(0.95, max(0.05, float(body.get("weight", 0.5))))
    mode = chat_of(body)
    key = {(prompt, mode)}
    with E.lock:
        anchors, report = anchor_targets(key) if body.get("protect", True) else (None, [])
        before = share_of(prompt, answers[0], answers[1], mode)
    items = [(prompt, answers[0], mode, target), (prompt, answers[1], mode, 1 - target)] + rehearsal_items(key)
    E.learned = [l for l in E.learned if (l["prompt"], l["mode"]) not in key]
    E.learned += [{"prompt": prompt, "answer": answers[0], "mode": mode, "weight": target},
                  {"prompt": prompt, "answer": answers[1], "mode": mode, "weight": 1 - target}]
    E.stream = build_stream(E.tokenizer, E.data, E.learned, E.model.cfg.block_size)
    E.last_learn = {"kind": "prefer", "prompt": prompt, "answers": answers, "chat": mode, "target": target,
                    "share_before": before, "anchors": report, "rehearsed": len(items) - 2, "done": False}

    def until():
        with E.lock:
            return abs(share_of(prompt, answers[0], answers[1], mode) - target) < 0.03

    batch = int(E.train_cfg.get("batch_size") or 32)
    start_job("learn", int(body.get("steps", 150)), float(body.get("lr", 1e-3)), batch,
              float(body.get("delay_ms", 15)), make_focus(items, anchors), label="tercih", until=until)
    return jsonify(ok=True, share_before=before)


@app.post("/api/anchors/remove")
def api_anchors_remove():
    prompt = request.json.get("prompt")
    E.anchors = [a for a in E.anchors if prompt is not None and a["prompt"] != prompt]
    return jsonify(anchors=E.anchors)


def busy():
    if E.status == "training":
        return jsonify(error="Model şu an eğitiliyor, bitmesini bekle ya da durdur."), 409
    return None


def model_list():
    items = []
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
            meta_path = p.with_suffix(".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            meta.update(name=p.stem, size_kb=round(p.stat().st_size / 1024))
            items.append(meta)
    return items


@app.get("/api/models")
def api_models():
    return jsonify(current=E.name, loaded=E.model is not None, models=model_list())


@app.post("/api/models/save")
def api_models_save():
    if err := need_model() or busy():
        return err
    E.name = safe_name(request.json.get("name", E.name))
    save_checkpoint()
    return jsonify(ok=True, name=E.name)


@app.post("/api/models/load")
def api_models_load():
    if err := busy():
        return err
    name = safe_name(request.json.get("name", ""))
    if not model_path(name).exists():
        return jsonify(error="Böyle bir model yok."), 404
    try:
        load_checkpoint(model_path(name), name)
    except Exception as e:
        return jsonify(error=f"Model açılamadı: {e}"), 400
    return jsonify(ok=True, name=E.name)


@app.post("/api/models/new")
def api_models_new():
    if err := busy():
        return err
    name = safe_name(request.json.get("name", "yeni-model"))
    if model_path(name).exists():
        return jsonify(error="Bu isimde bir model zaten var."), 400
    with E.lock:
        E.model = E.tokenizer = E.optimizer = None
        E.losses, E.runs, E.phases, E.learned, E.anchors = [], [], [], [], []
        E.name, E.status, E.sample, E.probe, E.last_learn = name, "idle", "", "", None
    return jsonify(ok=True, name=name)


@app.post("/api/models/delete")
def api_models_delete():
    name = safe_name(request.json.get("name", ""))
    if name == E.name and E.model is not None:
        return jsonify(error="Açık olan modeli silemezsin. Önce başka bir model yükle."), 400
    for p in (model_path(name), model_path(name).with_suffix(".json")):
        p.unlink(missing_ok=True)
    return jsonify(ok=True)


@app.get("/api/models/download/<name>")
def api_models_download(name):
    path = model_path(name)
    if not path.exists():
        return jsonify(error="Böyle bir model yok."), 404
    return send_file(path, as_attachment=True, download_name=path.name)


def import_checkpoint(src, name):
    ck = read_checkpoint(src)
    MODELS_DIR.mkdir(exist_ok=True)
    name = safe_name(name)
    shutil.copyfile(src, model_path(name))
    meta = dict(ck.get("meta") or {}, name=name)
    model_path(name).with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return name


@app.post("/api/models/upload")
def api_models_upload():
    f = request.files.get("file")
    if not f:
        return jsonify(error="Dosya seçilmedi."), 400
    base = safe_name(Path(f.filename or "model").stem)
    name, i = base, 2
    while model_path(name).exists():
        name, i = f"{base}-{i}", i + 1
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "upload.pt"
        f.save(src)
        try:
            name = import_checkpoint(src, name)
        except Exception as e:
            return jsonify(error=f"Yüklenemedi: {e}"), 400
    return jsonify(ok=True, name=name)


class HubError(Exception):
    pass


def hub_api():
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise HubError("huggingface_hub kurulu değil: pip install huggingface_hub")
    return HfApi()


def hub_call(fn):
    try:
        return fn()
    except HubError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        msg = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
        return jsonify(error=f"Hugging Face hatası: {msg}"), 400


MODEL_CARD = """---
library_name: pytorch
tags: [kai, tiny-gpt, educational]
---
# {repo}

kai ile eğitilmiş küçük GPT modelleri. Her `.pt` dosyası bir modeldir;
kai arayüzündeki **Modeller → Hugging Face → Çek** ile indirip kaldığın yerden eğitmeye devam edebilirsin.
"""


@app.get("/api/hub/status")
def api_hub_status():
    def run():
        try:
            info = hub_api().whoami()
        except HubError:
            raise
        except Exception:
            return jsonify(user=None)
        return jsonify(user=info.get("name"))
    return hub_call(run)


@app.post("/api/hub/push")
def api_hub_push():
    if err := need_model() or busy():
        return err
    repo_id = request.json.get("repo_id", "").strip()
    if "/" not in repo_id:
        return jsonify(error="Depo adı kullanıcı/depo biçiminde olmalı, örn. ali/kai-modelleri"), 400

    def run():
        api = hub_api()
        save_checkpoint()
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        files = api.list_repo_files(repo_id)
        if "README.md" not in files:
            api.upload_file(path_or_fileobj=MODEL_CARD.format(repo=repo_id).encode(), path_in_repo="README.md",
                            repo_id=repo_id, commit_message="Model kartı")
        path = model_path(E.name)
        api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo_id,
                        commit_message=f"{E.name}: {len(E.losses)} adım eğitim")
        api.upload_file(path_or_fileobj=str(path.with_suffix(".json")), path_in_repo=path.with_suffix(".json").name,
                        repo_id=repo_id, commit_message=f"{E.name}: bilgi")
        return jsonify(ok=True, url=f"https://huggingface.co/{repo_id}", file=path.name)
    return hub_call(run)


@app.post("/api/hub/list")
def api_hub_list():
    repo_id = request.json.get("repo_id", "").strip()

    def run():
        files = hub_api().list_repo_files(repo_id)
        return jsonify(models=sorted(f[:-3] for f in files if f.endswith(".pt")))
    return hub_call(run)


@app.post("/api/hub/pull")
def api_hub_pull():
    if err := busy():
        return err
    repo_id = request.json.get("repo_id", "").strip()
    name = safe_name(request.json.get("name", ""))

    def run():
        from huggingface_hub import hf_hub_download
        hub_api()
        src = hf_hub_download(repo_id=repo_id, filename=f"{name}.pt")
        import_checkpoint(src, name)
        load_checkpoint(model_path(name), name)
        return jsonify(ok=True, name=name)
    return hub_call(run)


if __name__ == "__main__":
    import sys
    import webbrowser
    install_pretrained()
    load_last_model()
    url = "http://127.0.0.1:5000"
    print(f"kai hazır → {url}")
    if "--open" in sys.argv:
        threading.Timer(1.5, webbrowser.open, args=[url]).start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
