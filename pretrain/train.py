"""Türkçe GPT ön eğitimi (kai model.py mimarisiyle).

Örnek:  python pretrain/train.py --preset 25m --data data_tr --out runs/tr25m
Devam:  aynı komut; runs/tr25m/ckpt.pt varsa kaldığı yerden sürer.
"""
import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import GPT, GPTConfig  # noqa: E402
from pretrain.prepare import parse_count  # noqa: E402

PRESETS = {
    "tiny": dict(n_layer=2, n_head=4, n_kv_head=2, n_embd=64, block_size=128),
    "25m": dict(n_layer=8, n_head=6, n_kv_head=2, n_embd=384, block_size=512),
    "50m": dict(n_layer=12, n_head=8, n_kv_head=2, n_embd=512, block_size=512),
    "100m": dict(n_layer=12, n_head=12, n_kv_head=4, n_embd=768, block_size=1024),
    "250m": dict(n_layer=20, n_head=16, n_kv_head=4, n_embd=1024, block_size=1024),
    "500m": dict(n_layer=24, n_head=20, n_kv_head=4, n_embd=1280, block_size=1024),
}

PROMPTS = ["Türkiye'nin başkenti", "Bir varmış bir yokmuş,", "Yapay zekâ", "Bugün hava çok"]


def build_model(preset, vocab, block_size=None):
    p = dict(PRESETS[preset])
    if block_size:
        p["block_size"] = block_size
    cfg = GPTConfig(vocab_size=vocab, norm="rms", mlp="swiglu", pos="rope", tie_embeddings=True, **p)
    model = GPT(cfg)
    std = 0.02 / math.sqrt(2 * cfg.n_layer)
    for name, prm in model.named_parameters():
        if name.endswith("proj.weight"):
            torch.nn.init.normal_(prm, mean=0.0, std=std)
    return model


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def autocast_for(device):
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if device == "mps":
        try:
            with torch.autocast("mps", dtype=torch.bfloat16):
                torch.ones(2, 2, device="mps") @ torch.ones(2, 2, device="mps")
            return torch.autocast("mps", dtype=torch.bfloat16)
        except Exception:
            return nullcontext()
    return nullcontext()


def make_optimizer(model, lr, wd, device):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    extra = {"fused": True} if device == "cuda" else {}
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, **extra)


def lr_at(step, total, peak, warmup, min_ratio=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


class Batches:
    def __init__(self, path, block, batch, device):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.block, self.batch, self.device = block, batch, device

    def __call__(self):
        ix = np.random.randint(0, len(self.data) - self.block - 1, self.batch)
        x = torch.from_numpy(np.stack([self.data[i:i + self.block] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([self.data[i + 1:i + 1 + self.block] for i in ix]).astype(np.int64))
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x.to(self.device), y.to(self.device)


@torch.no_grad()
def evaluate(model, batches, iters, ctx):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = batches()
        with ctx:
            model(x, y)
        losses.append(float(model.last_ce))
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def sample(model, tok, prompt, device, ctx, max_new=60, temperature=0.8, top_k=50, continuation_only=False):
    model.eval()
    ids = tok.encode(prompt).ids
    eot = tok.token_to_id("<|endoftext|>")
    x = torch.tensor([ids], device=device)
    for _ in range(max_new):
        with ctx:
            logits, _ = model(x[:, -model.cfg.block_size:])
        logits = logits[0, -1].float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[-1]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        if nxt.item() == eot:
            break
        x = torch.cat([x, nxt[None]], dim=1)
    model.train()
    return tok.decode(x[0, len(ids) if continuation_only else 0:].tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS, default="25m")
    ap.add_argument("--data", default="data_tr")
    ap.add_argument("--out", default="runs/tr25m")
    ap.add_argument("--block", type=int, default=0, help="bağlam uzunluğu (0: preset değeri)")
    ap.add_argument("--batch", type=int, default=16, help="mikro batch (GPU belleğine göre)")
    ap.add_argument("--accum", type=int, default=8, help="gradient biriktirme adımı")
    ap.add_argument("--tokens", type=parse_count, default=0, help="toplam eğitim tokenı (0: parametre × 20, Chinchilla)")
    ap.add_argument("--lr", type=float, default=0, help="tepe öğrenme hızı (0: boyuta göre)")
    ap.add_argument("--warmup", type=int, default=0, help="ısınma adımı (0: toplamın %2'si)")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=40)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--device", default=pick_device(), help="cuda (NVIDIA), mps (Apple M serisi) ya da cpu")
    ap.add_argument("--compile", action="store_true", help="torch.compile (Linux'ta hız kazandırır)")
    ap.add_argument("--checkpointing", action="store_true", help="bellek azsa: aktivasyonları yeniden hesapla")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    torch.manual_seed(1337)
    np.random.seed(1337)

    device = a.device
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        scaler = torch.amp.GradScaler("cuda", enabled=not torch.cuda.is_bf16_supported())
    else:
        scaler = torch.amp.GradScaler("cpu", enabled=False)
    ctx = autocast_for(device)

    ckpt_path = out / "ckpt.pt"
    resume = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path.exists() else None
    if resume and "optim" not in resume:
        sys.exit(f"{ckpt_path} eğitime devam edilebilecek bir kayıt değil (LoRA ile birleştirilmiş ya da dışa aktarılmış model; "
                 f"optimizer durumu yok). Bu klasöre dokunulmadı. Başka bir --out klasörü kullan.")
    if resume:
        a.preset = resume["args"]["preset"]
        a.block = resume["config"]["block_size"]
    model = build_model(a.preset, tok.get_vocab_size(), a.block or None)
    if resume:
        model.load_state_dict(resume["model"])
    model.to(device)
    model.grad_checkpointing = a.checkpointing
    cfg = model.cfg
    n_params = model.num_params()

    tokens_per_step = a.batch * a.accum * cfg.block_size
    total_tokens = a.tokens or 20 * n_params
    total_steps = max(1, int(total_tokens // tokens_per_step))
    peak_lr = a.lr or (3e-3 if n_params < 5e6 else 1e-3 if n_params < 50e6 else 6e-4 if n_params < 200e6 else 3e-4)
    warmup = a.warmup or max(10, total_steps // 50)

    train_data = Batches(data / "train.bin", cfg.block_size, a.batch, device)
    val_data = Batches(data / "val.bin", cfg.block_size, a.batch, device)
    available = len(train_data.data)
    opt = make_optimizer(model, peak_lr, a.wd, device)
    step = 0
    if resume:
        opt.load_state_dict(resume["optim"])
        for g in opt.param_groups:
            g["fused"] = True if device == "cuda" else None
        step = resume["step"]
    fwd = torch.compile(model) if a.compile else model

    print(f"model: {a.preset} · {n_params / 1e6:.1f}M parametre · bağlam {cfg.block_size} · cihaz {device}")
    print(f"adım başına {tokens_per_step:,} token · {total_steps:,} adım · toplam {total_tokens / 1e6:,.0f}M token "
          f"(veride {available / 1e6:,.0f}M var{' → veri tekrar görülecek' if total_tokens > available else ''})")
    print(f"öğrenme hızı {peak_lr:g} · ısınma {warmup} adım" + (f" · {step}. adımdan devam" if step else ""))
    (out / "config.json").write_text(json.dumps({"preset": a.preset, "params": n_params, **cfg.to_dict()}, indent=2))

    log = open(out / "log.jsonl", "a", encoding="utf-8")

    def save():
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step,
                    "config": cfg.to_dict(), "args": vars(a)}, ckpt_path.with_suffix(".tmp"))
        os.replace(ckpt_path.with_suffix(".tmp"), ckpt_path)

    model.train()
    t0 = time.time()
    try:
        while step < total_steps:
            lr = lr_at(step, total_steps, peak_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            loss_sum = 0.0
            for _ in range(a.accum):
                x, y = train_data()
                with ctx:
                    _, loss = fwd(x, y)
                scaler.scale(loss / a.accum).backward()
                loss_sum += float(loss.detach()) / a.accum
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if (out / "STOP").exists():
                (out / "STOP").unlink(missing_ok=True)
                raise KeyboardInterrupt

            if step % 10 == 0 or step == 1:
                dt = time.time() - t0
                t0 = time.time()
                tps = tokens_per_step * (10 if step > 1 else 1) / dt
                eta = (total_steps - step) * tokens_per_step / tps
                print(f"adım {step:>6}/{total_steps} · loss {loss_sum:.3f} · lr {lr:.2e} · grad {gnorm:.2f} · "
                      f"{tps / 1e3:,.1f}K token/sn · kalan {eta / 3600:.1f} sa", flush=True)
                log.write(json.dumps({"step": step, "total": total_steps, "loss": round(loss_sum, 4), "lr": lr, "tok_s": round(tps)}) + "\n")
                log.flush()

            if step % a.eval_every == 0 or step == total_steps:
                val = evaluate(model, val_data, a.eval_iters, ctx)
                print(f"── doğrulama loss {val:.3f} · perplexity {math.exp(val):,.1f}")
                for p in PROMPTS[:2]:
                    print(f"   » {sample(model, tok, p, device, ctx)!r}")
                log.write(json.dumps({"step": step, "val": round(val, 4)}) + "\n")
                log.flush()
                t0 = time.time()

            if step % a.save_every == 0 or step == total_steps:
                save()

    except KeyboardInterrupt:
        save()
        print(f"\nDurduruldu, {step}. adım kaydedildi. Aynı komutla devam eder.")
        sys.exit(130)

    print(f"Bitti. Model: {ckpt_path}  ·  Denemek için: python pretrain/sample.py --run {out}")


if __name__ == "__main__":
    main()
