"""Teacher panel: a large model behind an OpenAI-compatible API (EVREN by default) writes
question-answer data for a topic and grades kai's answers."""
import json
import os
import ssl
import random
import re
import threading
import urllib.error
import urllib.request

from flask import Blueprint, jsonify, request

import hf_lora

DEFAULT_URL = "https://evren-llmapi.ssyz.org.tr/v1"
GEN_BATCH = 40
JUDGE_BATCH = 15

bp = Blueprint("teacher", __name__)


class TeacherError(Exception):
    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


def ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


SSL = ssl_context()


def auth_headers(key):
    headers = {"Content-Type": "application/json", "User-Agent": "kai/1.0"}
    if key:
        headers.update({"Authorization": f"Bearer {key}", "X-API-Key": key})
    return headers


def open_url(req, timeout):
    return urllib.request.urlopen(req, timeout=timeout, context=SSL)


class Teacher:
    def __init__(self):
        self.key = os.environ.get("EVREN_LLM_KEY", "")
        self.base_url = os.environ.get("EVREN_LLM_URL", DEFAULT_URL)
        self.models, self.terms, self.connected = [], None, False
        self.remaining, self.spent, self.tokens = None, 0.0, 0
        self.job = {"status": "idle"}
        self.lock = threading.Lock()


T = Teacher()

GEN_PROMPT = """Sen bir eğitim verisi hazırlayıcısısın. Küçük bir Türkçe dil modelini ince ayarlamak için soru-cevap verisi üreteceksin.

KONU: {topic}
{source}
KURALLAR
1. Tam olarak {count} soru-cevap çifti üret.
2. Biçim kesinlikle şu olsun, başka hiçbir şey yazma (başlık, numara, açıklama yok):

S: soru metni
C: cevap metni

3. Her cevap tek satır olsun, en fazla 2 kısa cümle (yaklaşık 30 kelime). Madde işareti, liste, satır atlama kullanma.
4. Hiçbir yerde "->", "=>" veya "→" kullanma.
5. Soruları çeşitlendir: aynı bilgiyi farklı şekillerde sor (resmi, günlük dil, kısa, küçük harfle, soru işaretsiz); nedir, nasıl, neden, farkı ne, örnek ver gibi farklı soru tipleri kullan.
6. Aynı bilginin farklı sorularına tutarlı cevaplar ver, çelişme.
7. Yalnızca kaynakta olan veya kesin bildiğin bilgileri yaz, uydurma.
8. Cevaplar doğrudan cevapla başlasın ("Tabii", "Harika soru" gibi girişler olmasın).
{avoid}"""

JUDGE_PROMPT = """Bir öğrencinin cevaplarını değerlendiriyorsun. Her soru için doğru cevap verilmiş. Öğrencinin cevabı doğru cevapla aynı bilgiyi veriyorsa (farklı kelimelerle de olsa) DOĞRU, yanlış, eksik, alakasız veya anlamsızsa YANLIŞ de.

Sadece şu biçimde, her soru için bir satır yaz, başka hiçbir şey yazma:
1: DOĞRU
2: YANLIŞ

{items}"""


def explain(code, body):
    try:
        err = json.loads(body).get("error", {})
    except Exception:
        err = {}
    detail = err.get("message") if isinstance(err, dict) else str(err)
    if code == 401:
        return "API anahtarı geçersiz ya da iptal edilmiş."
    if code == 403 and "terms" in body.decode("utf-8", "ignore"):
        return "Önce kullanım şartlarını kabul etmen gerekiyor."
    if code == 429:
        return "Günlük token kotan ya da dakikalık sınır doldu. Biraz bekleyip tekrar dene."
    if code == 503:
        return "Sunucu şu an dolu (503). Biraz sonra tekrar dene."
    return f"API hatası {code}: {detail or body[:200].decode('utf-8', 'ignore')}"


def call(method, path, body=None, timeout=600):
    if not T.key:
        raise TeacherError("Önce API anahtarını girip bağlan.")
    req = urllib.request.Request(T.base_url.rstrip("/") + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers=auth_headers(T.key))
    try:
        with open_url(req, timeout) as r:
            remaining = r.headers.get("x-evren-daily-remaining-tokens")
            if remaining and remaining.isdigit():
                T.remaining = int(remaining)
            return json.loads(r.read() or b"{}"), r.headers
    except urllib.error.HTTPError as e:
        body = e.read()
        print(f"[öğretmen] {method} {path} → HTTP {e.code}: {body[:300].decode('utf-8', 'ignore')}", flush=True)
        raise TeacherError(explain(e.code, body), e.code)
    except urllib.error.URLError as e:
        print(f"[öğretmen] {method} {path} → bağlantı hatası: {e.reason}", flush=True)
        reason = str(e.reason)
        if "CERTIFICATE_VERIFY_FAILED" in reason:
            raise TeacherError("Güvenli bağlantı kurulamadı (sertifika doğrulanamadı). Terminalde şunu çalıştır: "
                               ".venv/bin/pip install --upgrade certifi  ve kai'yi yeniden başlat.")
        raise TeacherError(f"Bağlanılamadı: {reason}")


def price_of(model_id):
    m = next((m for m in T.models if m["id"] == model_id), None)
    return (m["price_in"], m["price_out"]) if m else (0.0, 0.0)


def chat(model, prompt, max_tokens, temperature):
    data, headers = call("POST", "/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": temperature, "thinking": False})
    usage = data.get("usage") or {}
    p_in, p_out = price_of(model)
    weight = float(headers.get("x-evren-quota-weight") or 1)
    with T.lock:
        T.tokens += usage.get("total_tokens", 0)
        T.spent += (usage.get("prompt_tokens", 0) * p_in + usage.get("completion_tokens", 0) * p_out) * weight
    choice = (data.get("choices") or [{}])[0]
    return (choice.get("message") or {}).get("content") or ""


def parse_pairs(text):
    pairs, q = [], None
    for line in text.splitlines():
        line = line.strip().strip("*").strip()
        m = re.match(r"^(S|Soru)\s*[:：]\s*(.+)$", line, re.I)
        if m:
            q = m.group(2).strip()
            continue
        m = re.match(r"^(C|Cevap)\s*[:：]\s*(.+)$", line, re.I)
        if m and q:
            pairs.append((q, m.group(2).strip()))
            q = None
    return pairs


def parse_verdicts(text, n):
    verdicts = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(\d+)\s*[:.)-]\s*(DO[ĞG]RU|YANLI[ŞS])", line.strip(), re.I)
        if m:
            verdicts[int(m.group(1))] = m.group(2).upper().startswith("DO")
    return [verdicts.get(i + 1, False) for i in range(n)]


def set_job(**kw):
    with T.lock:
        T.job.update(kw)


def run_job(target, *args):
    def wrapped():
        try:
            target(*args)
        except TeacherError as e:
            set_job(status="error", message=str(e))
        except Exception as e:
            set_job(status="error", message=f"Hata: {e}")
        finally:
            hf_lora.S.examining = False

    threading.Thread(target=wrapped, daemon=True).start()


def generate_job(topic, source, count, model, holdout):
    pairs, seen = [], set()
    source_text = f"KAYNAK BİLGİ (sadece buna dayan):\n{source}\n" if source else ""
    for _ in range(count // GEN_BATCH + 3):
        need = min(GEN_BATCH, count - len(pairs))
        if need <= 0:
            break
        avoid = ""
        if pairs:
            avoid = "9. Şu soruları tekrar sorma, yeni bilgiler ve yeni soru biçimleri kullan:\n" + \
                    "\n".join(f"- {q}" for q, _ in pairs[-60:])
        text = chat(model, GEN_PROMPT.format(topic=topic, source=source_text, count=need, avoid=avoid),
                    max_tokens=min(16000, need * 150 + 500), temperature=0.8)
        for q, a in parse_pairs(text):
            if q.lower() not in seen and len(pairs) < count:
                seen.add(q.lower())
                pairs.append((q, a))
        set_job(done=len(pairs), message=f"{len(pairs)} / {count} soru-cevap üretildi")
    if not pairs:
        raise TeacherError("Öğretmen modelin cevabında S:/C: biçiminde soru-cevap bulunamadı.")
    random.shuffle(pairs)
    n_test = round(len(pairs) * holdout)
    set_job(status="done", result={"train": pairs[n_test:], "test": pairs[:n_test]},
            message=f"{len(pairs)} soru-cevap hazır.")


def exam_job(items, model):
    results = []
    for i, it in enumerate(items):
        answer = hf_lora.generate_one(it["q"], 0, 80)
        results.append({**it, "answer": answer, "correct": False})
        set_job(done=i + 1, message=f"kai cevaplıyor: {i + 1} / {len(items)}")
    for start in range(0, len(results), JUDGE_BATCH):
        chunk = results[start:start + JUDGE_BATCH]
        listing = "\n\n".join(f"{j + 1}. Soru: {r['q']}\nDoğru cevap: {r['a']}\nÖğrencinin cevabı: {r['answer'] or '(boş)'}"
                              for j, r in enumerate(chunk))
        verdicts = parse_verdicts(chat(model, JUDGE_PROMPT.format(items=listing), max_tokens=20 * len(chunk) + 50,
                                       temperature=0.0), len(chunk))
        for r, ok in zip(chunk, verdicts):
            r["correct"] = ok
        set_job(message=f"öğretmen değerlendiriyor: {min(start + JUDGE_BATCH, len(results))} / {len(results)}")
    groups = {}
    for r in results:
        g = groups.setdefault(r["group"], {"correct": 0, "total": 0})
        g["total"] += 1
        g["correct"] += r["correct"]
    set_job(status="done", result={"items": results, "groups": groups}, message="Sınav bitti.")


def start(kind, total):
    with T.lock:
        if T.job.get("status") == "running":
            return jsonify(error="Öğretmen şu an başka bir işle meşgul."), 409
        T.job = {"status": "running", "kind": kind, "done": 0, "total": total, "message": "başlıyor…"}
    return None


@bp.post("/api/teacher/connect")
def connect():
    body = request.json or {}
    T.key = body.get("key", "").strip() or T.key
    T.base_url = body.get("base_url", "").strip() or T.base_url
    T.connected = False
    try:
        T.terms = call("GET", "/terms/status")[0]
        T.connected = True
        load_models()
    except TeacherError as e:
        if not (T.connected and e.code == 403):
            return jsonify(error=str(e)), 400
    return jsonify(state_dict())


def load_models():
    data, _ = call("GET", "/models")
    T.models = []
    for m in data.get("data", []):
        if m.get("task", "chat") != "chat":
            continue
        pr = m.get("pricing") or {}
        T.models.append({"id": m["id"], "price_in": pr.get("prompt_token_price") or 0.0,
                         "price_out": pr.get("completion_token_price") or 0.0,
                         "peak": bool((pr.get("peak") or {}).get("active_now"))})
    try:
        quota = call("GET", "/quota")[0]
        T.remaining = quota.get("remaining_tokens", quota.get("remaining", T.remaining))
    except TeacherError:
        pass


@bp.get("/api/teacher/terms")
def terms_text():
    try:
        return jsonify(call("GET", "/terms/text")[0])
    except TeacherError as e:
        return jsonify(error=str(e)), 400


@bp.post("/api/teacher/terms/accept")
def terms_accept():
    try:
        call("POST", "/terms/accept", {"version": int(request.json.get("version", 1))})
        T.terms = call("GET", "/terms/status")[0]
        load_models()
    except TeacherError as e:
        return jsonify(error=str(e)), 400
    return jsonify(state_dict())


def state_dict():
    with T.lock:
        return {"connected": T.connected, "has_key": bool(T.key), "base_url": T.base_url, "models": T.models,
                "terms": T.terms, "remaining": T.remaining, "spent": round(T.spent, 4), "tokens": T.tokens,
                "job": T.job}


@bp.get("/api/teacher/state")
def state():
    return jsonify(state_dict())


@bp.post("/api/teacher/generate")
def generate():
    body = request.json or {}
    topic = body.get("topic", "").strip()
    if not topic:
        return jsonify(error="Bir konu yaz."), 400
    count = max(10, min(400, int(body.get("count", 150))))
    if (err := start("generate", count)):
        return err
    run_job(generate_job, topic, body.get("source", "").strip()[:20000], count, body.get("model") or "auto",
            max(0.0, min(0.5, float(body.get("holdout", 0.2)))))
    return jsonify(ok=True)


@bp.post("/api/teacher/exam")
def exam():
    body = request.json or {}
    items = [{"q": str(i["q"]), "a": str(i["a"]), "group": i.get("group", "test")} for i in body.get("items", [])][:120]
    if not items:
        return jsonify(error="Sınav için soru yok. Önce soru-cevap üret."), 400
    if hf_lora.S.model is None:
        return jsonify(error="Önce İnce ayar sayfasında bir model yükle."), 400
    if hf_lora.busy():
        return jsonify(error="Model şu an meşgul (eğitim ya da yükleme sürüyor)."), 409
    if (err := start("exam", len(items))):
        return err
    hf_lora.S.examining = True
    run_job(exam_job, items, body.get("model") or "auto")
    return jsonify(ok=True)
