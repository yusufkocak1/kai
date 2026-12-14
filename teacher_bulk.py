"""Bulk data from the teacher: expand categories into thousands of topic titles, then write
question-answer pairs for each topic. Everything is appended to data_teacher/ so the job can be
stopped and resumed at any time."""
import datetime
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Blueprint, jsonify, request

import teacher
from teacher import T, TeacherError

ROOT = Path(__file__).parent
DATA = ROOT / "data_teacher"
TOPICS = DATA / "topics.jsonl"
PAIRS = DATA / "pairs.jsonl"
DONE = DATA / "done.txt"
STATS = DATA / "stats.json"
TOPIC_BATCH = 80

CATEGORIES = [
    "Türkiye coğrafyası, bölgeler ve iller", "Türkiye'nin doğal güzellikleri ve tarihi yerleri", "Türk tarihi ve Cumhuriyet dönemi",
    "Osmanlı Devleti tarihi", "Dünya tarihi ve önemli olaylar", "Dünya coğrafyası, ülkeler ve başkentler",
    "Fizik kavramları ve günlük hayatta fizik", "Kimya ve maddenin yapısı", "Biyoloji, hücre ve canlılar",
    "İnsan vücudu ve organlar", "Sağlıklı yaşam, beslenme ve spor", "İlk yardım ve temel sağlık bilgisi",
    "Matematik kavramları", "Geometri ve ölçme", "Astronomi, gezegenler ve uzay araştırmaları",
    "Bilgisayarın temelleri ve donanım", "Yazılım ve programlama kavramları", "İnternet, ağlar ve siber güvenlik",
    "Yapay zekâ ve veri bilimi", "Teknoloji tarihi ve icatlar", "Ekonomi ve kişisel finans",
    "İş hayatı, iletişim ve yönetim", "Temel hukuk kavramları ve vatandaşlık", "Türk edebiyatı, yazarlar ve eserler",
    "Dünya edebiyatı", "Türkçe dil bilgisi ve yazım kuralları", "Deyimler ve atasözleri",
    "Felsefe ve düşünürler", "Psikoloji ve davranış", "Eğitim ve verimli öğrenme yöntemleri",
    "Müzik, çalgılar ve türler", "Resim, heykel ve sanat tarihi", "Mimari ve ünlü yapılar",
    "Sinema ve tiyatro", "Spor dalları ve kuralları", "Türk mutfağı ve yemekler",
    "Dünya mutfakları ve pişirme teknikleri", "Ev, bahçe ve gündelik pratik bilgiler", "Hayvanlar ve yaşam alanları",
    "Bitkiler, tarım ve ormanlar", "Çevre, iklim ve doğa koruma", "Enerji kaynakları",
    "Ulaşım, otomobiller ve trafik", "Havacılık ve denizcilik", "Meslekler ve çalışma hayatı",
    "Gelenekler, bayramlar ve kültür", "Dinler tarihi ve inanç kültürü", "Bilim insanları ve buluşları",
    "Doğal afetler ve korunma yolları", "Görgü kuralları ve sosyal hayat",
]

TOPIC_PROMPT = """Küçük bir Türkçe dil modeline genel kültür öğreteceğiz. Aşağıdaki kategori için konu başlıkları yazacaksın.

KATEGORİ: {category}

KURALLAR
1. Tam olarak {count} farklı konu başlığı yaz.
2. Her satıra bir başlık yaz. Numara, madde işareti, açıklama yazma.
3. Başlıklar kısa (2-8 kelime), somut ve birbirinden farklı olsun. Hem temel hem ileri konuları kapsa.
4. Hakkında kesin ve doğru bilgi verilebilecek konular seç; tartışmalı, güncel siyaset veya kişisel veri içeren konuları seçme.
{avoid}"""

bp = Blueprint("teacher_bulk", __name__)


class Bulk:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.job = {"status": "idle"}
        self.stats = {"spent": 0.0, "tokens": 0, "calls": 0}
        if STATS.exists():
            self.stats.update(json.loads(STATS.read_text()))


B = Bulk()


def read_jsonl(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def append_lines(path, lines):
    DATA.mkdir(exist_ok=True)
    with B.lock, open(path, "a", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in lines)


def done_topics():
    return set(DONE.read_text(encoding="utf-8").splitlines()) if DONE.exists() else set()


def count_lines(path):
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def peak_now():
    now = datetime.datetime.now()
    return now.weekday() < 5 and 9 <= now.hour < 18


def ask(model, prompt, max_tokens, temperature):
    for attempt in range(60):
        if B.stop.is_set():
            raise InterruptedError
        try:
            data, headers = teacher.call("POST", "/chat/completions", {
                "model": model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": temperature, "thinking": False}, timeout=300)
            break
        except TeacherError as e:
            if e.code not in (429, 500, 502, 503, 504) and e.code is not None:
                raise
            set_job(message=f"API şu an yanıt vermiyor ya da sınır doldu; 60 sn sonra tekrar denenecek ({attempt + 1}).")
            B.stop.wait(60)
    else:
        raise TeacherError("API uzun süre yanıt vermedi, iş durduruldu.")
    usage = data.get("usage") or {}
    p_in, p_out = teacher.price_of(model)
    cost = (usage.get("prompt_tokens", 0) * p_in + usage.get("completion_tokens", 0) * p_out) * float(headers.get("x-evren-quota-weight") or 1)
    with B.lock:
        B.stats["spent"] += cost
        B.stats["tokens"] += usage.get("total_tokens", 0)
        B.stats["calls"] += 1
        DATA.mkdir(exist_ok=True)
        STATS.write_text(json.dumps(B.stats))
    with T.lock:
        T.spent += cost
        T.tokens += usage.get("total_tokens", 0)
    return ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def set_job(**kw):
    with B.lock:
        B.job.update(kw)


def clean_title(line):
    line = re.sub(r"^\s*(\d+[.)-]|[-*•])\s*", "", line).strip().strip("*").strip()
    return line if 2 <= len(line) <= 90 and not line.endswith(":") else ""


def topics_job(model, target, budget):
    existing = read_jsonl(TOPICS)
    limit = B.stats["spent"] + budget
    seen = {t["topic"].lower() for t in existing}
    saved = len(existing)
    per_cat = -(-target // len(CATEGORIES))
    by_cat = {}
    for t in existing:
        by_cat.setdefault(t["category"], []).append(t["topic"])
    for category in CATEGORIES:
        have = by_cat.get(category, [])
        tries = 0
        while len(have) < per_cat and saved < target and tries < per_cat // TOPIC_BATCH + 4:
            tries += 1
            if B.stats["spent"] >= limit:
                return set_job(status="done", message=f"Bütçe sınırına ({budget} CR) ulaşıldı, durdu. Bütçeyi artırıp tekrar başlatabilirsin.")
            need = min(TOPIC_BATCH, per_cat - len(have), target - saved)
            avoid = "5. Şunları tekrar yazma:\n" + "\n".join(f"- {t}" for t in have[-120:]) if have else ""
            text = ask(model, TOPIC_PROMPT.format(category=category, count=need, avoid=avoid), need * 25 + 300, 0.9)
            new = []
            for line in text.splitlines():
                title = clean_title(line)
                if title and title.lower() not in seen and len(new) < need:
                    seen.add(title.lower())
                    new.append(title)
            append_lines(TOPICS, [json.dumps({"category": category, "topic": t}, ensure_ascii=False) for t in new])
            have += new
            saved += len(new)
            set_job(done=min(saved, target), total=target, message=f"{saved:,} / {target:,} konu başlığı · şu an: {category}")
        if saved >= target:
            break
    set_job(status="done", done=min(saved, target), total=target,
            message=f"{saved:,} konu başlığı hazır. Şimdi soru-cevap üretimini başlatabilirsin.")


def one_topic(model, item, per_topic):
    prompt = teacher.GEN_PROMPT.format(topic=f"{item['topic']} ({item['category']})", source="", count=per_topic, avoid="")
    pairs = teacher.parse_pairs(ask(model, prompt, per_topic * 150 + 400, 0.7))[:per_topic]
    append_lines(PAIRS, [json.dumps({"topic": item["topic"], "q": q, "a": a}, ensure_ascii=False) for q, a in pairs])
    append_lines(DONE, [item["topic"]])
    return len(pairs)


def pairs_job(model, per_topic, budget, workers, wait_peak):
    done = done_topics()
    todo = [t for t in read_jsonl(TOPICS) if t["topic"] not in done]
    random.Random(0).shuffle(todo)
    total = len(done) + len(todo)
    start_spent, start_done, t0 = B.stats["spent"], len(done), time.time()
    limit = start_spent + budget
    finished = len(done)
    pairs_total = count_lines(PAIRS)

    def progress():
        n = finished - start_done
        per = (B.stats["spent"] - start_spent) / n if n else 0
        rate = n / max(1, time.time() - t0)
        left = (total - finished) / rate if rate else 0
        set_job(done=finished, total=total, pairs=pairs_total, cost_per_topic=round(per, 5),
                projected=round(per * (total - finished), 2), eta=round(left),
                message=f"{finished:,} / {total:,} konu · {pairs_total:,} soru-cevap")

    with ThreadPoolExecutor(workers) as pool:
        futures = set()
        it = iter(todo)
        while True:
            while len(futures) < workers and not B.stop.is_set():
                if B.stats["spent"] >= limit:
                    B.stop.set()
                    set_job(stopped_reason=f"Bütçe sınırına ({budget} CR) ulaşıldı.")
                    break
                if wait_peak and peak_now():
                    set_job(message="Hafta içi 09:00–18:00 arası kredi 2 kat harcanıyor; 18:00'i bekliyor…")
                    B.stop.wait(60)
                    continue
                item = next(it, None)
                if item is None:
                    break
                futures.add(pool.submit(one_topic, model, item, per_topic))
            if not futures:
                break
            finished_now = [f for f in futures if f.done()]
            if not finished_now:
                time.sleep(0.3)
                continue
            for f in finished_now:
                futures.discard(f)
                try:
                    pairs_total += f.result()
                    finished += 1
                except InterruptedError:
                    pass
                except TeacherError:
                    B.stop.set()
                    raise
            progress()
    progress()
    reason = B.job.get("stopped_reason") or ("Durduruldu." if B.stop.is_set() else "Bitti.")
    set_job(status="done", message=f"{reason} {finished:,} / {total:,} konu · {pairs_total:,} soru-cevap · data_teacher/pairs.jsonl")


def run(target, *args):
    def wrapped():
        try:
            target(*args)
        except InterruptedError:
            set_job(status="done", message="Durduruldu. Aynı düğmeyle kaldığı yerden devam eder.")
        except TeacherError as e:
            set_job(status="error", message=str(e))
        except Exception as e:
            set_job(status="error", message=f"Hata: {e}")

    with B.lock:
        if B.job.get("status") == "running":
            return jsonify(error="Toplu üretim zaten çalışıyor."), 409
        B.job = {"status": "running", "kind": target.__name__, "done": 0, "total": 0, "message": "başlıyor…"}
    B.stop.clear()
    threading.Thread(target=wrapped, daemon=True).start()
    return jsonify(ok=True)


def state_dict():
    with B.lock:
        job = dict(B.job)
        stats = dict(B.stats)
    return {"job": job, "spent": round(stats["spent"], 3), "tokens": stats["tokens"], "topics": count_lines(TOPICS),
            "done": count_lines(DONE), "pairs": count_lines(PAIRS), "peak": peak_now(), "categories": len(CATEGORIES)}


@bp.get("/api/teacher/bulk/state")
def state():
    return jsonify(state_dict())


@bp.post("/api/teacher/bulk/topics")
def start_topics():
    body = request.json or {}
    if not T.connected:
        return jsonify(error="Önce öğretmene bağlan."), 400
    return run(topics_job, body.get("model") or "auto", max(100, min(50000, int(body.get("target", 10000)))),
               float(body.get("budget", 20)))


@bp.post("/api/teacher/bulk/pairs")
def start_pairs():
    body = request.json or {}
    if not T.connected:
        return jsonify(error="Önce öğretmene bağlan."), 400
    if not count_lines(TOPICS):
        return jsonify(error="Önce konu başlıklarını üret."), 400
    return run(pairs_job, body.get("model") or "auto", max(3, min(40, int(body.get("per_topic", 10)))),
               float(body.get("budget", 20)), max(1, min(8, int(body.get("workers", 4)))), bool(body.get("wait_peak", True)))


@bp.post("/api/teacher/bulk/stop")
def stop():
    B.stop.set()
    return jsonify(ok=True)


@bp.get("/api/teacher/bulk/sample")
def sample():
    pairs = read_jsonl(PAIRS)[-400:]
    topics = read_jsonl(TOPICS)
    return jsonify(pairs=random.sample(pairs, min(8, len(pairs))), topics=[t["topic"] for t in random.sample(topics, min(12, len(topics)))])
