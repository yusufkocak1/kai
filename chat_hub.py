"""Chat terminal backend: one streaming chat API over local runs, Hugging Face models,
the LoRA studio's patched model and any OpenAI-compatible endpoint."""
import json
import re
import threading
import time
import urllib.error
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import torch
from flask import Blueprint, Response, jsonify, request, stream_with_context

import hf_lora
import teacher
from model import GPT, GPTConfig
from pretrain_studio import pick_device, tokenizer_path

ROOT = Path(__file__).parent
RUNS_DIR = ROOT / "runs"
EOT, USER, ASSISTANT = "<|endoftext|>", "<|user|>", "<|assistant|>"
PRESETS = {
    "evren": "https://evren-llmapi.ssyz.org.tr/v1",
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "openai": "https://api.openai.com/v1",
}

bp = Blueprint("chat_hub", __name__)


class Hub:
    def __init__(self):
        self.lock = threading.Lock()
        self.apis = {}
        self.hf_repos = []
        self.loaded = None


H = Hub()


def local_runs():
    items = []
    for ck in sorted(RUNS_DIR.glob("*/ckpt.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        d = ck.parent
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        chat = (d / "tokenizer.json").exists() and USER in (d / "tokenizer.json").read_text(encoding="utf-8")[:300_000]
        size = f"{cfg['params'] / 1e6:.0f}M · " if cfg.get("params") else ""
        items.append({"id": f"run:{d.name}", "label": d.name, "kind": "run",
                      "detail": f"senin modelin · {size}{'sohbet' if chat else 'metin devam ettirir'}"})
    return items


def shared_api():
    T = teacher.T
    if not (T.connected and T.models):
        return None, None
    name = "evren" if T.base_url.rstrip("/") == teacher.DEFAULT_URL else "ogretmen"
    return name, {"base_url": T.base_url, "key": T.key, "models": [m["id"] for m in T.models]}


def find_api(name):
    if name in H.apis:
        return H.apis[name]
    shared_name, api = shared_api()
    return api if name == shared_name else None


def available():
    items = local_runs()
    if hf_lora.S.model is not None:
        items.append({"id": "lora:current", "label": f"lora:{hf_lora.S.repo_id}", "kind": "lora",
                      "detail": f"İnce ayar sayfasındaki model{' + ' + hf_lora.S.adapter + ' yaması' if hf_lora.S.adapter else ''}"})
    for repo in H.hf_repos:
        items.append({"id": f"hf:{repo}", "label": repo, "kind": "hf", "detail": "Hugging Face modeli (bu bilgisayarda çalışır)"})
    for name, api in H.apis.items():
        for m in api["models"]:
            items.append({"id": f"api:{name}:{m}", "label": f"{name}/{m}", "kind": "api", "detail": f"API · {api['base_url']}"})
    shared_name, api = shared_api()
    if api and shared_name not in H.apis:
        for m in api["models"]:
            items.append({"id": f"api:{shared_name}:{m}", "label": f"{shared_name}/{m}", "kind": "api", "shared": True,
                          "detail": "Öğretmen sayfasındaki bağlantı"})
    return items


class LocalRun:
    def __init__(self, name):
        from tokenizers import Tokenizer
        d = RUNS_DIR / Path(name).name
        ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
        self.tok = Tokenizer.from_file(str(tokenizer_path(d, ck["args"])))
        self.model = GPT(GPTConfig(**ck["config"]))
        self.model.load_state_dict(ck["model"])
        self.device = pick_device()
        self.model.to(self.device).eval()
        self.ctx = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else nullcontext()
        self.chat = self.tok.token_to_id(USER) is not None
        self.stops = {i for i in (self.tok.token_to_id(EOT), self.tok.token_to_id(USER)) if i is not None}
        self.mtime = (d / "ckpt.pt").stat().st_mtime
        self.path = d

    def prompt_ids(self, messages, system, max_tokens):
        budget = self.model.cfg.block_size - max_tokens
        if not self.chat:
            text = (system + "\n" if system else "") + messages[-1]["content"]
            return self.tok.encode(text).ids[-budget:]
        ids = []
        for m in reversed(messages):
            if m["role"] == "user":
                turn = self.tok.encode(f"{USER}\n{m['content'].strip()}\n{ASSISTANT}\n").ids
            else:
                turn = self.tok.encode(m["content"]).ids + [self.tok.token_to_id(EOT)]
            if ids and len(turn) + len(ids) > budget:
                break
            ids = turn + ids
        if system:
            ids = self.tok.encode(f"{USER}\n{system.strip()}\n{ASSISTANT}\nTamam.").ids + [self.tok.token_to_id(EOT)] + ids
        return ids[-budget:]

    @torch.no_grad()
    def stream(self, messages, system, temperature, max_tokens, top_p, stop):
        max_tokens = min(max_tokens, self.model.cfg.block_size // 2)
        ids = self.prompt_ids(messages, system, max_tokens)
        out, sent = [], ""
        for _ in range(max_tokens):
            if stop.is_set():
                break
            x = torch.tensor([ids[-self.model.cfg.block_size:]], device=self.device)
            with self.ctx:
                logits, _ = self.model(x)
            logits = logits[0, -1].float()
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                probs = torch.softmax(logits / temperature, -1)
                sorted_p, order = probs.sort(descending=True)
                keep = sorted_p.cumsum(0) - sorted_p < top_p
                nxt = int(order[keep][torch.multinomial(sorted_p[keep] / sorted_p[keep].sum(), 1)])
            if nxt in self.stops:
                break
            ids.append(nxt)
            out.append(nxt)
            text = self.tok.decode(out)
            if not text.endswith("�") and len(text) > len(sent):
                yield {"t": "token", "text": text[len(sent):]}
                sent = text
        yield {"t": "count", "tokens": len(out)}


class HFModel:
    def __init__(self, repo=None, model=None, tokenizer=None, plain=lambda q: q):
        self.plain = plain
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(repo)
            device = pick_device()
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).to(device).eval()
        else:
            self.model, self.tok = model, tokenizer

    def stream(self, messages, system, temperature, max_tokens, top_p, stop):
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        tok = self.tok
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        if tok.chat_template:
            try:
                text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            except Exception:
                text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            enc = tok(text, return_tensors="pt", add_special_tokens=False)
        else:
            enc = tok(self.plain(messages[-1]["content"]), return_tensors="pt")
        device = next(self.model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

        class Stop(StoppingCriteria):
            def __call__(self, *args, **kwargs):
                return stop.is_set()

        kw = dict(**enc, max_new_tokens=max_tokens, streamer=streamer, stopping_criteria=StoppingCriteriaList([Stop()]),
                  pad_token_id=tok.pad_token_id or tok.eos_token_id)
        kw.update(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 else kw.update(do_sample=False)
        errors = []

        def run():
            try:
                with torch.no_grad():
                    self.model.generate(**kw)
            except Exception as e:
                errors.append(e)
                streamer.end()

        threading.Thread(target=run, daemon=True).start()
        count = 0
        for piece in streamer:
            if piece:
                count += 1
                yield {"t": "token", "text": piece}
        if errors:
            raise errors[0]
        yield {"t": "count", "tokens": count, "approx": True}


def api_request(api, path, body=None, timeout=600):
    req = urllib.request.Request(api["base_url"].rstrip("/") + path, headers=teacher.auth_headers(api.get("key")),
                                 method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode())
    try:
        return teacher.open_url(req, timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(teacher.explain(e.code, e.read()))
    except urllib.error.URLError as e:
        raise RuntimeError(f"Bağlanılamadı ({api['base_url']}): {e.reason}")


def api_stream(api, model, messages, system, temperature, max_tokens, top_p, stop, thinking):
    body = {"model": model, "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "stream": True,
            "stream_options": {"include_usage": True}}
    if thinking is not None:
        body["thinking"] = thinking
    resp = api_request(api, "/chat/completions", body)
    usage = None
    with resp:
        for raw in resp:
            if stop.is_set():
                break
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                if reasoning:
                    yield {"t": "reasoning", "text": reasoning}
                if delta.get("content"):
                    yield {"t": "token", "text": delta["content"]}
    if usage:
        yield {"t": "count", "tokens": usage.get("completion_tokens", 0), "prompt_tokens": usage.get("prompt_tokens", 0)}


def local_backend(model_id):
    kind, name = model_id.split(":", 1)
    with H.lock:
        cur = H.loaded
        fresh = cur and cur[0] == model_id and (kind != "run" or cur[1].mtime == (RUNS_DIR / name / "ckpt.pt").stat().st_mtime)
        if fresh:
            return cur[1], False
        H.loaded = None
    backend = LocalRun(name) if kind == "run" else HFModel(repo=name)
    with H.lock:
        H.loaded = (model_id, backend)
    return backend, True


def events(body, stop):
    model_id = body.get("model", "")
    messages = [{"role": m["role"], "content": str(m["content"])} for m in body.get("messages", []) if m.get("content")]
    system = (body.get("system") or "").strip()
    temperature = max(0.0, min(2.0, float(body.get("temperature", 0.7))))
    max_tokens = max(1, min(32768, int(body.get("max_tokens", 512))))
    top_p = max(0.05, min(1.0, float(body.get("top_p", 0.95))))
    thinking = body.get("thinking")
    if not messages or messages[-1]["role"] != "user":
        raise RuntimeError("Mesaj yok.")
    kind = model_id.split(":", 1)[0]
    if kind == "api":
        _, name, model = model_id.split(":", 2)
        api = find_api(name)
        if not api:
            raise RuntimeError(f"'{name}' bağlantısı yok. /connect ile yeniden bağlan.")
        yield from api_stream(api, model, messages, system, temperature, max_tokens, top_p, stop, thinking)
        return
    if kind == "lora":
        if hf_lora.S.model is None:
            raise RuntimeError("İnce ayar sayfasında yüklü model yok.")
        if hf_lora.busy():
            raise RuntimeError("İnce ayar sayfasındaki model şu an meşgul (eğitim ya da sınav sürüyor).")
        yield from HFModel(model=hf_lora.S.model, tokenizer=hf_lora.S.tokenizer, plain=hf_lora.prompt_text).stream(
            messages, system, temperature, max_tokens, top_p, stop)
        return
    if kind not in ("run", "hf"):
        raise RuntimeError("Bilinmeyen model. /model ile seç.")
    if kind == "run" and not (RUNS_DIR / model_id.split(":", 1)[1] / "ckpt.pt").exists():
        raise RuntimeError("Bu model klasörü bulunamadı.")
    yield {"t": "status", "text": "model yükleniyor…"}
    backend, loaded_now = local_backend(model_id)
    if loaded_now:
        yield {"t": "status", "text": "model hazır"}
    yield from backend.stream(messages, system, temperature, max_tokens, top_p, stop)


@bp.get("/api/chat/models")
def models():
    return jsonify(models=available(), presets=PRESETS,
                   connections=[{"name": n, "base_url": a["base_url"], "models": len(a["models"])} for n, a in H.apis.items()],
                   teacher_key=bool(teacher.T.key))


@bp.post("/api/chat/connect")
def connect():
    body = request.json or {}
    kind = body.get("kind", "api")
    if kind == "hf":
        repo = body.get("repo", "").strip()
        if not re.fullmatch(r"[\w.\-]+/[\w.\-]+", repo):
            return jsonify(error="Model adı kullanici/model biçiminde olmalı."), 400
        if repo not in H.hf_repos:
            H.hf_repos.append(repo)
        return jsonify(models=available())
    name = re.sub(r"[^\w\-]+", "-", body.get("name", "").strip().lower()).strip("-") or "api"
    base_url = (body.get("base_url") or PRESETS.get(name, "")).strip()
    if not base_url.startswith(("http://", "https://")):
        return jsonify(error="API adresi http:// ya da https:// ile başlamalı."), 400
    key = body.get("key", "").strip()
    if not key and teacher.T.key and base_url.rstrip("/") == teacher.T.base_url.rstrip("/"):
        key = teacher.T.key
    if not key and name == "evren":
        import os
        key = os.environ.get("EVREN_LLM_KEY", "")
    api = {"base_url": base_url, "key": key, "models": []}
    try:
        with api_request(api, "/models", timeout=30) as r:
            data = json.loads(r.read() or b"{}")
    except RuntimeError as e:
        return jsonify(error=str(e)), 400
    api["models"] = [m["id"] for m in data.get("data", []) if m.get("task", "chat") == "chat"]
    if not api["models"]:
        return jsonify(error="Bağlandı ama sohbet modeli bulunamadı."), 400
    H.apis[name] = api
    if key and not teacher.T.connected and (name == "evren" or base_url.rstrip("/") == teacher.T.base_url.rstrip("/")):
        teacher.T.key, teacher.T.base_url = key, base_url
    return jsonify(models=available(), connected=name, count=len(api["models"]))


@bp.post("/api/chat/disconnect")
def disconnect():
    name = (request.json or {}).get("name", "")
    H.apis.pop(name, None)
    if name in H.hf_repos:
        H.hf_repos.remove(name)
    return jsonify(models=available())


@bp.post("/api/chat/send")
def send():
    body = request.json or {}
    stop = threading.Event()

    @stream_with_context
    def generate():
        t0, first, count, extra = time.time(), None, 0, {}
        try:
            for ev in events(body, stop):
                if ev["t"] == "count":
                    extra = ev
                    continue
                if ev["t"] == "token":
                    first = first or time.time()
                    count += 1
                yield json.dumps(ev, ensure_ascii=False) + "\n"
        except GeneratorExit:
            stop.set()
            raise
        except Exception as e:
            yield json.dumps({"t": "error", "text": str(e)}, ensure_ascii=False) + "\n"
            return
        tokens = extra.get("tokens") or count
        gen_time = time.time() - (first or t0)
        yield json.dumps({"t": "done", "tokens": tokens, "seconds": round(time.time() - t0, 2),
                          "first_token": round((first or time.time()) - t0, 2),
                          "tok_s": round(tokens / gen_time, 1) if gen_time > 0 and first else None,
                          "prompt_tokens": extra.get("prompt_tokens")}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson", headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})
