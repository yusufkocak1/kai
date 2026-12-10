"""Türkçe ön eğitim verisi hazırlar: FineWeb-2 (tur_Latn) → tokenizer → train.bin / val.bin

Örnek:  python pretrain/prepare.py --tokens 500M --out data_tr
"""
import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = "datasets/HuggingFaceFW/fineweb-2/data/tur_Latn"
EOT = "<|endoftext|>"


def parse_count(s):
    m = re.fullmatch(r"([\d.]+)\s*([KMB]?)", s.strip().upper())
    if not m:
        raise argparse.ArgumentTypeError(f"anlaşılmadı: {s} (örn. 500M, 2B)")
    return int(float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m.group(2)])


def open_parquet(path):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    f = HfFileSystem().open(path, "rb", block_size=8 * 2**20)
    return pq.ParquetFile(f)


def shard_paths(split):
    from huggingface_hub import HfFileSystem
    return sorted(HfFileSystem().glob(f"{REPO}/{split}/*.parquet"))


def documents(split, min_score, min_chars, start=(0, 0)):
    """(shard, row_group, text) üretir; start=(shard, row_group) kaldığı yerden devam eder."""
    for si, path in enumerate(shard_paths(split)):
        if si < start[0]:
            continue
        pf = open_parquet(path)
        first = start[1] if si == start[0] else 0
        for rg in range(first, pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text", "language_score"])
            texts = tbl.column("text").to_pylist()
            scores = tbl.column("language_score").to_pylist()
            yield si, rg, [t for t, sc in zip(texts, scores) if sc >= min_score and len(t) >= min_chars]


def train_tokenizer(out, vocab_size, budget_chars, min_score, min_chars):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    seen = 0

    def texts():
        nonlocal seen
        for _, _, docs in documents("train", min_score, min_chars):
            for d in docs:
                yield d
                seen += len(d)
            print(f"\r  tokenizer verisi: {seen / 1e6:,.0f} / {budget_chars / 1e6:,.0f} M karakter", end="", flush=True)
            if seen >= budget_chars:
                return

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[EOT], min_frequency=2,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts(), trainer)
    print()
    tok.save(str(out / "tokenizer.json"))
    return tok


def fertility(tok, texts):
    words = sum(len(t.split()) for t in texts)
    tokens = sum(len(e.ids) for e in tok.encode_batch(texts))
    return tokens / max(1, words)


def write_split(tok, split, path, limit, min_score, min_chars, state_file=None):
    eot = tok.token_to_id(EOT)
    state = json.loads(state_file.read_text()) if state_file and state_file.exists() else {"shard": 0, "rg": 0, "tokens": 0}
    written = state["tokens"]
    if written >= limit:
        return written
    mode = "ab" if written else "wb"
    t0, start_tokens = time.time(), written
    with open(path, mode) as f:
        for si, rg, docs in documents(split, min_score, min_chars, (state["shard"], state["rg"])):
            ids = []
            for enc in tok.encode_batch(docs):
                ids.extend(enc.ids)
                ids.append(eot)
            ids = ids[:limit - written]
            np.asarray(ids, dtype=np.uint16).tofile(f)
            written += len(ids)
            if state_file:
                f.flush()
                state_file.write_text(json.dumps({"shard": si, "rg": rg + 1, "tokens": written}))
            rate = (written - start_tokens) / max(1e-6, time.time() - t0)
            eta = (limit - written) / max(1, rate)
            print(f"\r  {split}: {written / 1e6:,.1f} / {limit / 1e6:,.0f} M token · {rate / 1e3:,.0f} bin token/sn · kalan ~{eta / 60:,.0f} dk",
                  end="", flush=True)
            if written >= limit:
                break
    print()
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=parse_count, default=parse_count("500M"), help="eğitim için kaç token (örn. 500M, 10B)")
    ap.add_argument("--val-tokens", type=parse_count, default=parse_count("5M"))
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--tokenizer-chars", type=parse_count, default=parse_count("300M"), help="tokenizer eğitimi için karakter")
    ap.add_argument("--min-score", type=float, default=0.95, help="dil tespiti güveni (0-1)")
    ap.add_argument("--min-chars", type=int, default=200, help="bundan kısa belgeleri at")
    ap.add_argument("--out", default="data_tr")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.vocab > 65535:
        sys.exit("vocab 65535'ten küçük olmalı (uint16)")

    from tokenizers import Tokenizer
    if (out / "tokenizer.json").exists():
        print("1/3 Tokenizer zaten var, kullanılıyor.")
        tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    else:
        print(f"1/3 Türkçe BPE tokenizer eğitiliyor (sözlük {a.vocab:,})…")
        tok = train_tokenizer(out, a.vocab, a.tokenizer_chars, a.min_score, a.min_chars)

    print("2/3 Doğrulama verisi (eğitimde hiç görülmeyecek)…")
    write_split(tok, "test", out / "val.bin", a.val_tokens, a.min_score, a.min_chars, out / "val_state.json")
    sample = list(itertools.islice((t for _, _, docs in documents("test", a.min_score, a.min_chars) for t in docs), 300))
    report = {"vocab": tok.get_vocab_size(), "fertility": round(fertility(tok, sample), 3)}
    try:
        from transformers import AutoTokenizer
        ref = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        words = sum(len(t.split()) for t in sample)
        report["fertility_qwen"] = round(sum(len(ref(t)["input_ids"]) for t in sample) / words, 3)
    except Exception:
        pass
    print(f"  kelime başına token: {report['fertility']}" +
          (f" (karşılaştırma: Qwen2.5 tokenizer'ı {report['fertility_qwen']})" if "fertility_qwen" in report else ""))

    print(f"3/3 Eğitim verisi: {a.tokens / 1e6:,.0f} M token. Yarıda kesilirse aynı komutla kaldığı yerden devam eder.")
    total = write_split(tok, "train", out / "train.bin", a.tokens, a.min_score, a.min_chars, out / "train_state.json")
    report["train_tokens"] = total
    report["val_tokens"] = int((out / "val.bin").stat().st_size // 2)
    (out / "meta.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Hazır: {out}/train.bin ({total / 1e6:,.0f} M token), val.bin, tokenizer.json")


if __name__ == "__main__":
    main()
