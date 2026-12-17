"""SFT: ön eğitilmiş Türkçe modele soru-cevap (sohbet) öğretir.

Örnek:  python pretrain/sft.py --base runs/tr25m --out runs/tr25m-sft
Sohbet: python pretrain/sample.py --run runs/tr25m-sft --chat
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import GPT, GPTConfig  # noqa: E402
from pretrain.train import autocast_for, lr_at, make_optimizer, pick_device, sample  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EOT, USER, ASSISTANT = "<|endoftext|>", "<|user|>", "<|assistant|>"
DEMO = [
    "Türkiye'nin başkenti neresidir?",
    "Sağlıklı yaşamak için üç öneri ver.",
    "Adın ne?",
    "Kedi ile köpek arasındaki fark nedir?",
]


def chat_prompt(question):
    return f"{USER}\n{question.strip()}\n{ASSISTANT}\n"


def alpaca_pairs():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("TFLai/Turkish-Alpaca", "data.json", repo_type="dataset")
    for r in json.load(open(path, encoding="utf-8")):
        q = r["instruction"].strip() + ("\n\n" + r["input"].strip() if r["input"].strip() else "")
        yield q, r["output"].strip()


def merve_pairs():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("merve/turkish_instructions", "instructions.csv", repo_type="dataset")
    for r in csv.DictReader(open(path, encoding="utf-8")):
        r = {k.strip(): (v or "").strip() for k, v in r.items()}
        yield r["talimat"] + ("\n\n" + r["giriş"] if r["giriş"] else ""), r["çıktı"]


def kai_pairs():
    text = (ROOT / "data" / "kai_100k.txt").read_text(encoding="utf-8")
    for chunk in text.split("\n\n"):
        lines = chunk.strip().split("\n", 1)
        if len(lines) == 2 and lines[0].startswith("S: ") and lines[1].startswith("C: "):
            yield lines[0][3:], lines[1][3:]


def teacher_pairs():
    path = ROOT / "data_teacher" / "pairs.jsonl"
    if not path.exists():
        sys.exit("data_teacher/pairs.jsonl yok. Önce Öğretmen sayfasından toplu veri üret.")
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        yield r["q"], r["a"]


SOURCES = {"alpaca": alpaca_pairs, "merve": merve_pairs, "kai": kai_pairs, "teacher": teacher_pairs}


def load_tokenizer(base_tok_path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(base_tok_path))
    tok.add_special_tokens([USER, ASSISTANT])
    return tok


def encode(tok, q, a, block):
    p = tok.encode(chat_prompt(q)).ids
    r = tok.encode(a).ids + [tok.token_to_id(EOT)]
    if len(p) > block // 2:
        return None
    ids = (p + r)[:block + 1]
    labels = ([-1] * len(p) + r)[:block + 1]
    return ids, labels


def batches(examples, batch, pad, device, block):
    width = max(len(e[0]) for e in examples) - 1
    if device == "mps":
        width = next(w for w in (block // 4, block // 2, block) if w >= width)
    else:
        width = min(block, -(-width // 64) * 64)
    x = torch.full((batch, width), pad)
    y = torch.full_like(x, -1)
    for i, (ids, labels) in enumerate(examples):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        y[i, :n] = torch.tensor(labels[1:])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, data, batch, pad, device, ctx):
    model.eval()
    losses = []
    for i in range(0, len(data), batch):
        x, y = batches(data[i:i + batch], batch, pad, device, model.cfg.block_size)
        with ctx:
            model(x, y)
        losses.append(float(model.last_ce))
    model.train()
    return sum(losses) / len(losses)


def show_demo(model, tok, device, ctx, title):
    print(f"── {title}")
    for q in DEMO:
        a = sample(model, tok, chat_prompt(q), device, ctx, max_new=60, temperature=0.7, top_k=40, continuation_only=True)
        print(f"   S: {q}\n   C: {a.strip()!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="runs/tr25m", help="ön eğitilmiş model klasörü")
    ap.add_argument("--out", default="runs/tr25m-sft")
    ap.add_argument("--sources", default="alpaca,kai", help=f"virgülle: {', '.join(SOURCES)}")
    ap.add_argument("--kai-limit", type=int, default=15000, help="kai verisinden en fazla kaç soru")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0, help="0: ön eğitimin tepe hızının 1/3'ü")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--device", default=pick_device())
    a = ap.parse_args()

    base, out = Path(a.base), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"
    resume = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path.exists() else None
    if resume and "optim" not in resume:
        sys.exit(f"{ckpt_path} eğitime devam edilebilecek bir kayıt değil (LoRA ile birleştirilmiş ya da dışa aktarılmış model; "
                 f"optimizer durumu yok). Bu klasöre dokunulmadı. Başka bir --out klasörü kullan.")
    base_ck = torch.load(base / "ckpt.pt", map_location="cpu", weights_only=False)
    tok = load_tokenizer(Path(base_ck["args"]["data"]) / "tokenizer.json")
    tok.save(str(out / "tokenizer.json"))

    if resume:
        model = GPT(GPTConfig(**resume["config"]))
        model.load_state_dict(resume["model"])
    else:
        model = GPT(GPTConfig(**base_ck["config"]))
        model.load_state_dict(base_ck["model"])
        old = model.cfg.vocab_size
        with torch.no_grad():
            model.resize_vocab(tok.get_vocab_size())
            model.tok_emb.weight[old:] = model.tok_emb.weight[:old].mean(0)
    device = a.device
    model.to(device)
    block = model.cfg.block_size

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    ctx = autocast_for(device)

    rng = random.Random(0)
    examples = []
    for name in a.sources.split(","):
        pairs = list(SOURCES[name.strip()]())
        if name.strip() == "kai":
            rng.shuffle(pairs)
            pairs = pairs[:a.kai_limit]
        enc = [e for e in (encode(tok, q, r, block) for q, r in pairs if q and r) if e]
        print(f"veri: {name} · {len(enc):,} örnek ({len(pairs) - len(enc)} tanesi çok uzun olduğu için atıldı)")
        examples += enc
    rng.shuffle(examples)
    n_val = min(500, len(examples) // 50)
    val, train = examples[:n_val], examples[n_val:]

    steps_per_epoch = max(1, len(train) // (a.batch * a.accum))
    total_steps = max(1, int(steps_per_epoch * a.epochs))
    n = model.num_params()
    pretrain_lr = base_ck["args"].get("lr") or (3e-3 if n < 5e6 else 1e-3 if n < 50e6 else 6e-4 if n < 200e6 else 3e-4)
    peak_lr = a.lr or pretrain_lr / 3
    warmup = max(10, total_steps // 30)
    opt = make_optimizer(model, peak_lr, 0.0, device)
    step = 0
    if resume:
        opt.load_state_dict(resume["optim"])
        for g in opt.param_groups:
            g["fused"] = True if device == "cuda" else None
        step = resume["step"]
    pad = tok.token_to_id(EOT)

    print(f"model {model.num_params() / 1e6:.1f}M · {len(train):,} eğitim, {len(val)} doğrulama örneği · "
          f"{total_steps} adım ({a.epochs:g} tur) · öğrenme hızı {peak_lr:g}" + (f" · {step}. adımdan devam" if step else ""))
    if not resume:
        show_demo(model, tok, device, ctx, "SFT'den ÖNCE (model sadece metin sürdürüyor)")
        print(f"── doğrulama loss {evaluate(model, val, a.batch, pad, device, ctx):.3f}")

    def save():
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step, "config": model.cfg.to_dict(),
                    "args": {**vars(a), "data": str(out), "base": str(base)}}, ckpt_path.with_suffix(".tmp"))
        os.replace(ckpt_path.with_suffix(".tmp"), ckpt_path)

    (out / "config.json").write_text(json.dumps({"preset": base_ck["args"].get("preset"), "params": model.num_params(),
                                                 "sft": True, **model.cfg.to_dict()}, indent=2))
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    order, cursor = [], 0
    model.train()
    t0, start_step = time.time(), step
    try:
        while step < total_steps:
            lr = lr_at(step, total_steps, peak_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            loss_sum = 0.0
            for _ in range(a.accum):
                if cursor + a.batch > len(order):
                    order, cursor = random.sample(range(len(train)), len(train)), 0
                x, y = batches([train[i] for i in order[cursor:cursor + a.batch]], a.batch, pad, device, block)
                cursor += a.batch
                with ctx:
                    _, loss = model(x, y)
                (loss / a.accum).backward()
                loss_sum += float(loss.detach()) / a.accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if device == "mps":
                torch.mps.empty_cache()
            if (out / "STOP").exists():
                (out / "STOP").unlink(missing_ok=True)
                raise KeyboardInterrupt

            if step % 10 == 0 or step == 1:
                now = time.time()
                per_step = (now - t0) / max(1, step - start_step)
                t0, start_step = now, step
                print(f"adım {step:>5}/{total_steps} · loss {loss_sum:.3f} · lr {lr:.2e} · {per_step:.1f} sn/adım · "
                      f"kalan {(total_steps - step) * per_step / 3600:.1f} sa", flush=True)
                log.write(json.dumps({"step": step, "total": total_steps, "loss": round(loss_sum, 4)}) + "\n")
                log.flush()
            if step % a.eval_every == 0 or step == total_steps:
                v = evaluate(model, val, a.batch, pad, device, ctx)
                print(f"── doğrulama loss {v:.3f} · perplexity {math.exp(v):,.1f}")
                log.write(json.dumps({"step": step, "val": round(v, 4)}) + "\n")
                show_demo(model, tok, device, ctx, f"{step}. adımda")
                if device == "mps":
                    torch.mps.empty_cache()
                save()

    except KeyboardInterrupt:
        save()
        print(f"\nDurduruldu, {step}. adım kaydedildi. Aynı komutla devam eder.")
        sys.exit(130)

    print(f"Bitti. Sohbet için: python pretrain/sample.py --run {out} --chat")


if __name__ == "__main__":
    main()
