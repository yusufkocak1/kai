"""Eğitilen Türkçe modelle metin üret.

Örnek:  python pretrain/sample.py --run runs/tr25m --prompt "İstanbul'da bir gün"
Etkileşimli: --prompt vermezsen sorar.
"""
import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import sample  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import GPT, GPTConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/tr25m")
    ap.add_argument("--data", default="", help="tokenizer.json klasörü (boşsa eğitimdeki)")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--n", type=int, default=3, help="kaç farklı devam")
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    a = ap.parse_args()

    from tokenizers import Tokenizer
    ck = torch.load(Path(a.run) / "ckpt.pt", map_location="cpu", weights_only=False)
    tok = Tokenizer.from_file(str(Path(a.data or ck["args"]["data"]) / "tokenizer.json"))
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    print(f"{ck['step']}. adımdaki model · {model.num_params() / 1e6:.1f}M parametre")

    prompts = [a.prompt] if a.prompt else iter(lambda: input("\nbaşlangıç metni (boş = çık): ").strip(), "")
    for p in prompts:
        for i in range(a.n):
            text = sample(model, tok, p, device, ctx, a.tokens, a.temperature, a.top_k)
            print(f"\n[{i + 1}] {text}")


if __name__ == "__main__":
    main()
