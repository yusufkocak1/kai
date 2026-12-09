import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 32
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 32

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x, record=None):
        B, T, C = x.shape
        head_size = C // self.n_head
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, head_size).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(head_size)
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        if record is not None:
            record["attention"] = att[0, :, -1, :]
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)

    def forward(self, x, record=None):
        h = F.gelu(self.fc(x))
        if record is not None:
            record["mlp_in"] = x[0, -1]
            record["mlp"] = h[0, -1]
        return self.proj(h)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, record=None):
        x = x + self.attn(self.ln1(x), record)
        x = x + self.mlp(self.ln2(x), record)
        if record is not None:
            record["residual"] = x[0, -1]
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, records=None):
        T = idx.shape[1]
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        if records is not None:
            records.append({"embedding": x[0, -1]})
        for block in self.blocks:
            rec = {} if records is not None else None
            x = block(x, rec)
            if rec is not None:
                records.append(rec)
        x = self.ln_f(x)
        if records is not None:
            records.append({"final": x[0, -1]})
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def next_token_probs(self, ids):
        idx = torch.tensor([ids[-self.cfg.block_size:]])
        logits, _ = self(idx)
        return F.softmax(logits[0, -1], dim=-1)

    @torch.no_grad()
    def trace(self, ids, top_outputs=14, max_edges=180):
        records = []
        idx = torch.tensor([ids[-self.cfg.block_size:]])
        logits, _ = self(idx, records=records)
        probs = F.softmax(logits[0, -1], dim=-1)
        top = torch.argsort(probs, descending=True)[:top_outputs]

        layers = []
        for block, rec in zip(self.blocks, records[1:-1]):
            fc_flow = block.mlp.fc.weight * rec["mlp_in"][None, :]
            proj_flow = block.mlp.proj.weight * rec["mlp"][None, :]
            layers.append({
                "attention": rec["attention"].tolist(),
                "mlp": rec["mlp"].tolist(),
                "residual": rec["residual"].tolist(),
                "edges_in": strongest_edges(fc_flow.T, max_edges),
                "edges_out": strongest_edges(proj_flow.T, max_edges),
            })
        out_flow = self.head.weight[top] * records[-1]["final"][None, :]
        return {
            "embedding": records[0]["embedding"].tolist(),
            "layers": layers,
            "top": top.tolist(),
            "probs": probs,
            "edges_head": strongest_edges(out_flow.T, max_edges),
        }


def strongest_edges(flow, k):
    flat = flow.flatten()
    k = min(k, flat.numel())
    values, idx = torch.topk(flat.abs(), k)
    scale = values[0].item() + 1e-9
    cols = flow.shape[1]
    return [[int(i) // cols, int(i) % cols, round(flat[i].item() / scale, 3)] for i in idx]
