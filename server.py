import re
import threading
import time
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory

from model import GPT, GPTConfig
from tokenizer import Tokenizer

torch.set_num_threads(1)

ROOT = Path(__file__).parent
CHECKPOINT = ROOT / "checkpoints" / "kai.pt"
MAX_TEXT_CHARS = 2_000_000

app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="")


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.tokenizer = None
        self.model = None
        self.optimizer = None
        self.data = {"mode": "pairs", "pairs": [], "text": "", "tokenizer": "char", "merges": 0}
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


E = Engine()


def paragraphs(text):
    parts = re.split(r"\n\s*\n", text[:MAX_TEXT_CHARS])
    return [re.sub(r"\s*\n\s*", " ", p).strip() for p in parts if p.strip()]


def clean_data(raw):
    pairs = [[str(q).strip(), str(a).strip()] for q, a in raw.get("pairs", []) if str(q).strip() and str(a).strip()]
    return {
        "mode": "text" if raw.get("mode") == "text" else "pairs",
        "pairs": pairs,
        "text": str(raw.get("text", ""))[:MAX_TEXT_CHARS],
        "tokenizer": "bpe" if raw.get("tokenizer") == "bpe" else "char",
        "merges": max(0, int(raw.get("merges", 0))),
    }


def corpus_of(data, learned):
    parts = [q + "\n" + a for q, a in data["pairs"]] if data["mode"] == "pairs" else paragraphs(data["text"])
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
    if data["mode"] == "pairs":
        seqs = [encode_example(tok, "pairs", q, a)[1:] for q, a in data["pairs"]]
    else:
        seqs = [tok.encode(p) + [tok.end_id] for p in paragraphs(data["text"])]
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


def prompt_ids(prompt):
    return encode_example(E.tokenizer, E.data["mode"], prompt)


def greedy(ids, max_tokens=60):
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
def answer_probability(prompt, answer):
    tok = E.tokenizer
    ctx = prompt_ids(prompt)
    target = tok.encode(answer) + [tok.end_id]
    total = 0.0
    for t in target:
        with E.lock:
            total += float(torch.log(E.model.next_token_probs(ctx)[t] + 1e-12))
        ctx = ctx + [t]
    return round(float(torch.exp(torch.tensor(total / len(target)))), 4)


def save_checkpoint():
    CHECKPOINT.parent.mkdir(exist_ok=True)
    with E.lock:
        torch.save({
            "config": E.model.cfg.to_dict(),
            "model": E.model.state_dict(),
            "optimizer": E.optimizer.state_dict(),
            "tokenizer": E.tokenizer.to_dict(),
            "data": E.data,
            "train_cfg": E.train_cfg,
            "learned": E.learned,
            "losses": E.losses[-20000:],
            "runs": E.runs,
        }, CHECKPOINT)


def load_checkpoint():
    if not CHECKPOINT.exists():
        return
    ck = torch.load(CHECKPOINT, weights_only=False)
    E.tokenizer = Tokenizer.from_dict(ck["tokenizer"])
    E.model = GPT(GPTConfig(**ck["config"]))
    E.model.load_state_dict(ck["model"])
    E.optimizer = torch.optim.AdamW(E.model.parameters(), lr=3e-3)
    E.optimizer.load_state_dict(ck["optimizer"])
    E.data, E.train_cfg, E.learned, E.losses = ck["data"], ck["train_cfg"], ck["learned"], ck["losses"]
    E.runs = ck.get("runs", [])
    E.stream = build_stream(E.tokenizer, E.data, E.learned, E.model.cfg.block_size)
    E.probe = probe_of(E.data)
    E.sample = greedy(prompt_ids(E.probe))
    E.status = "ready"
    print(f"Kayıtlı model yüklendi: {CHECKPOINT}")


def probe_of(data):
    if data["mode"] == "pairs" and data["pairs"]:
        return data["pairs"][0][0]
    paras = paragraphs(data["text"])
    return paras[0][:24] if paras else ""


def run_job(steps, lr, batch_size, delay_ms, focus=None):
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
                ce = E.model.last_ce
                if focus is not None:
                    _, focus_loss = E.model(focus[0], focus[1])
                    loss = loss + focus_loss
                E.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(E.model.parameters(), 1.0)
                E.optimizer.step()
                E.model.eval()
            E.losses.append(ce)
            E.step = step
            if step == 1 or step % every == 0:
                E.sample = greedy(prompt_ids(E.probe))
            if delay_ms:
                time.sleep(delay_ms / 1000)
        E.sample = greedy(prompt_ids(E.probe))
        if E.job == "learn" and E.last_learn:
            r = E.last_learn
            r["after"] = answer_probability(r["prompt"], r["answer"])
            r["new_answer"] = greedy(prompt_ids(r["prompt"]))
            r["done"] = True
        save_checkpoint()
    except Exception as e:
        E.sample = f"HATA: {e}"
        raise
    finally:
        E.status = "ready"


def start_job(kind, steps, lr, batch_size, delay_ms, focus=None):
    E.status, E.job, E.step, E.steps, E.stop = "training", kind, 0, steps, False
    threading.Thread(target=run_job, args=(steps, lr, batch_size, delay_ms, focus), daemon=True).start()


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
    if not reset:
        current, wanted = E.model.cfg.to_dict(), arch.to_dict()
        if any(current[k] != wanted[k] for k in ARCH_KEYS):
            return jsonify(error="Model mimarisini değiştirdin. Bunun için 'Sıfırdan eğit' gerekiyor."), 400
    if not corpus_of(data, []).strip():
        return jsonify(error="Veri boş. Önce birkaç örnek ya da biraz metin gir."), 400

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
    E.data, E.train_cfg = data, train_cfg
    E.stream = build_stream(E.tokenizer, data, E.learned, arch.block_size)
    E.probe = probe_of(data)
    E.last_learn = None
    start_job("train", int(train_cfg["steps"] or 800), float(train_cfg["lr"] or 3e-3),
              int(train_cfg["batch_size"] or 32), float(train_cfg["delay_ms"] or 0))
    return jsonify(ok=True, params=E.model.num_params(), active_params=E.model.active_params(), unknown=unknown_chars(corpus_of(data, [])))


@app.post("/api/stop")
def api_stop():
    E.stop = True
    return jsonify(ok=True)


@app.get("/api/state")
def api_state():
    m = E.model
    return jsonify(
        status=E.status,
        job=E.job,
        step=E.step,
        steps=E.steps,
        losses=downsample(E.losses),
        runs=E.runs,
        total_steps=len(E.losses),
        sample=E.sample,
        probe=E.probe,
        mode=E.data["mode"],
        config=None if m is None else m.cfg.to_dict(),
        params=None if m is None else m.num_params(),
        active_params=None if m is None else m.active_params(),
        learned=len(E.learned),
        last_learn=E.last_learn,
    )


@app.post("/api/predict")
def api_predict():
    if err := need_model():
        return err
    prompt = request.json.get("prompt", "")
    tr = serialize_trace(prompt_ids(prompt))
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
    max_tokens = int(body.get("max_tokens", 60))
    gen = torch.Generator().manual_seed(int(time.time() * 1000) % 2**31)
    base = prompt_ids(prompt)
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
    ids = prompt_ids(body.get("prompt", ""))
    answer = [int(i) for i in body.get("ids", [])] + [E.tokenizer.end_id]
    steps = []
    for t in answer:
        steps.append(serialize_trace(ids, chosen=t))
        ids = ids + [t]
    return jsonify(steps=steps)


@app.post("/api/learn")
def api_learn():
    if err := need_model():
        return err
    if E.status == "training":
        return jsonify(error="Model şu an eğitiliyor, biraz bekle."), 409
    body = request.json
    prompt, answer = body.get("prompt", "").strip(), body.get("answer", "").strip()
    if not prompt or not answer:
        return jsonify(error="Soru ve cevap boş olamaz."), 400
    unknown = unknown_chars(prompt + answer)
    if unknown:
        return jsonify(error=f"Sözlükte olmayan karakterler var: {' '.join(unknown)}. Bunları öğretmek için veriye ekleyip sıfırdan eğitmelisin."), 400
    steps = int(body.get("steps", 60))
    mode = E.data["mode"]
    E.learned.append({"prompt": prompt, "answer": answer, "mode": mode})
    E.stream = build_stream(E.tokenizer, E.data, E.learned, E.model.cfg.block_size)
    seq = encode_example(E.tokenizer, mode, prompt, answer)[-(E.model.cfg.block_size + 1):]
    focus = (torch.tensor([seq[:-1]]), torch.tensor([seq[1:]]))
    E.last_learn = {"prompt": prompt, "answer": answer, "before": answer_probability(prompt, answer), "done": False}
    batch = int(E.train_cfg.get("batch_size") or 32)
    start_job("learn", steps, float(body.get("lr", 2e-3)), batch, float(body.get("delay_ms", 15)), focus)
    return jsonify(ok=True, before=E.last_learn["before"])


if __name__ == "__main__":
    load_checkpoint()
    print("kai hazır → http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
