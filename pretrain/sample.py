"""Eğitilen Türkçe modelle metin üret.

Örnek:  python pretrain/sample.py --run runs/tr25m --prompt "İstanbul'da bir gün"
Etkileşimli: --prompt vermezsen sorar.  SFT'li modelle sohbet: --chat
"""
import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import sample  # noqa: E402
from sft import ASSISTANT, chat_prompt  # noqa: E402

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
    ap.add_argument("--chat", action="store_true", help="soru-cevap biçimi (SFT sonrası)")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    ck = torch.load(Path(a.run) / "ckpt.pt", map_location="cpu", weights_only=False)
    tok_dir = Path(a.data) if a.data else Path(a.run) if (Path(a.run) / "tokenizer.json").exists() else Path(ck["args"]["data"])
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    print(f"{ck['step']}. adımdaki model · {model.num_params() / 1e6:.1f}M parametre")

    if a.chat and tok.token_to_id(ASSISTANT) is None:
        sys.exit("Bu model SFT görmemiş. Önce: python pretrain/sft.py")
    label = "soru" if a.chat else "başlangıç metni"
    prompts = [a.prompt] if a.prompt else iter(lambda: input(f"\n{label} (boş = çık): ").strip(), "")
    for p in prompts:
        for i in range(1 if a.chat and not a.prompt else a.n):
            if a.chat:
                text = sample(model, tok, chat_prompt(p), device, ctx, a.tokens, a.temperature, a.top_k, continuation_only=True)
                print(f"kai: {text.strip()}")
            else:
                text = sample(model, tok, p, device, ctx, a.tokens, a.temperature, a.top_k)
                print(f"\n[{i + 1}] {text}")


if __name__ == "__main__":
    main()
