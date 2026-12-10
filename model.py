import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

AUX_LOSS_COEF = 0.01


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 32
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 32
    n_kv_head: int = 0
    norm: str = "layer"
    mlp: str = "gelu"
    pos: str = "learned"
    n_expert: int = 0
    top_k: int = 2
    tie_embeddings: bool = False

    @property
    def kv_heads(self):
        return self.n_kv_head or self.n_head

    @property
    def head_size(self):
        return self.n_embd // self.n_head

    def to_dict(self):
        return asdict(self)

    def validate(self):
        if self.n_embd % self.n_head:
            return "Embedding boyutu, head sayısına tam bölünmeli."
        if self.n_head % self.kv_heads:
            return "Head sayısı, KV head sayısına tam bölünmeli."
        if self.pos == "rope" and self.head_size % 2:
            return "RoPE için head boyutu (embedding / head) çift olmalı."
        if self.n_expert and not 1 <= self.top_k <= self.n_expert:
            return "top-k, uzman sayısından büyük olamaz."
        return None


def dense_hidden(cfg):
    if cfg.mlp == "swiglu":
        return (8 * cfg.n_embd // 3 + 7) // 8 * 8
    return 4 * cfg.n_embd


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def make_norm(cfg):
    return RMSNorm(cfg.n_embd) if cfg.norm == "rms" else nn.LayerNorm(cfg.n_embd)


def rope_tables(block_size, head_size, base=10000.0):
    inv_freq = 1.0 / base ** (torch.arange(0, head_size, 2).float() / head_size)
    angles = torch.outer(torch.arange(block_size).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    T = x.shape[2]
    c, s = cos[:T], sin[:T]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2).type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv = cfg.kv_heads
        self.head_size = cfg.head_size
        self.use_rope = cfg.pos == "rope"
        kv_dim = self.n_kv * self.head_size
        self.qkv = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * kv_dim)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.set_block_size(cfg.block_size)

    def set_block_size(self, n):
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, n, n), persistent=False)
        if self.use_rope:
            cos, sin = rope_tables(n, self.head_size)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x, record=None):
        B, T, C = x.shape
        hs, kv_dim = self.head_size, self.n_kv * self.head_size
        q, k, v = self.qkv(x).split([C, kv_dim, kv_dim], dim=2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_kv, hs).transpose(1, 2)
        v = v.view(B, T, self.n_kv, hs).transpose(1, 2)
        if self.use_rope:
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)
        if self.n_kv != self.n_head:
            group = self.n_head // self.n_kv
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
        if record is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
            att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
            att = F.softmax(att, dim=-1)
            record["attention"] = att[0, :, -1, :]
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg, hidden):
        super().__init__()
        self.swiglu = cfg.mlp == "swiglu"
        self.fc = nn.Linear(cfg.n_embd, hidden)
        if self.swiglu:
            self.up = nn.Linear(cfg.n_embd, hidden)
        self.proj = nn.Linear(hidden, cfg.n_embd)

    def compute(self, x):
        h = F.silu(self.fc(x)) * self.up(x) if self.swiglu else F.gelu(self.fc(x))
        return self.proj(h), h

    def forward(self, x, record=None):
        y, h = self.compute(x)
        if record is not None:
            record["mlp_in"] = x[0, -1]
            record["mlp"] = h[0, -1]
        return y

    def flow(self, record):
        hidden = self.fc.weight.shape[0]
        return self.fc.weight, self.proj.weight, torch.ones(hidden), torch.ones(hidden)


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_expert = cfg.n_expert
        self.top_k = cfg.top_k
        self.expert_size = max(8, dense_hidden(cfg) // cfg.top_k)
        self.router = nn.Linear(cfg.n_embd, cfg.n_expert, bias=False)
        self.experts = nn.ModuleList(MLP(cfg, self.expert_size) for _ in range(cfg.n_expert))
        self.aux_loss = torch.tensor(0.0)

    def forward(self, x, record=None):
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        probs = F.softmax(self.router(flat), dim=-1)
        top_p, top_i = probs.topk(self.top_k, dim=-1)
        gates = top_p / top_p.sum(-1, keepdim=True)

        out = None
        for e, expert in enumerate(self.experts):
            rows, slot = (top_i == e).nonzero(as_tuple=True)
            if len(rows):
                y, _ = expert.compute(flat[rows])
                y = y * gates[rows, slot, None].to(y.dtype)
                if out is None:
                    out = torch.zeros(flat.shape, dtype=y.dtype, device=flat.device)
                out.index_add_(0, rows, y)

        routed = F.one_hot(top_i, self.n_expert).float().sum(1).mean(0) / self.top_k
        self.aux_loss = self.n_expert * (routed * probs.mean(0)).sum()

        if record is not None:
            last = T - 1
            hidden = torch.zeros(self.n_expert, self.expert_size)
            for slot, e in enumerate(top_i[last].tolist()):
                _, h = self.experts[e].compute(flat[last:last + 1])
                hidden[e] = h[0]
            record["mlp_in"] = flat[last]
            record["mlp"] = hidden.flatten()
            record["router"] = probs[last]
            record["selected"] = top_i[last]
            record["gates"] = gates[last]
            record["route_all"] = top_i[:T, 0]
        return out.view(B, T, C)

    def flow(self, record):
        w_in = torch.cat([e.fc.weight for e in self.experts], dim=0)
        w_out = torch.cat([e.proj.weight for e in self.experts], dim=1)
        in_mask = torch.zeros(self.n_expert, self.expert_size)
        out_scale = torch.zeros(self.n_expert, self.expert_size)
        for e, g in zip(record["selected"].tolist(), record["gates"].tolist()):
            in_mask[e] = 1.0
            out_scale[e] = g
        return w_in, w_out, in_mask.flatten(), out_scale.flatten()


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = MoE(cfg) if cfg.n_expert else MLP(cfg, dense_hidden(cfg))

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
        if cfg.pos == "learned":
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = make_norm(cfg)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight
        self.last_ce = 0.0
        self.grad_checkpointing = False

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def active_params(self):
        total = self.num_params()
        for block in self.blocks:
            if isinstance(block.mlp, MoE):
                per_expert = sum(p.numel() for p in block.mlp.experts[0].parameters())
                total -= (block.mlp.n_expert - block.mlp.top_k) * per_expert
        return total

    def forward(self, idx, targets=None, records=None):
        T = idx.shape[1]
        x = self.tok_emb(idx)
        if self.cfg.pos == "learned":
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        if records is not None:
            records.append({"embedding": x[0, -1]})
        for block in self.blocks:
            rec = {} if records is not None else None
            if self.grad_checkpointing and self.training and rec is None:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
                continue
            x = block(x, rec)
            if rec is not None:
                records.append(rec)
        x = self.ln_f(x)
        if records is not None:
            records.append({"final": x[0, -1]})
        logits = self.head(x)
        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            self.last_ce = ce.detach()
            aux = sum(b.mlp.aux_loss for b in self.blocks if isinstance(b.mlp, MoE))
            loss = ce + AUX_LOSS_COEF * aux
        return logits, loss

    @torch.no_grad()
    def load_state_dict(self, state, strict=True, assign=False):
        state = {k: v for k, v in state.items() if not k.endswith(".mask")}
        return super().load_state_dict(state, strict=strict, assign=assign)

    def set_block_size(self, n):
        if self.cfg.pos != "rope":
            raise ValueError("Bağlam sadece RoPE kullanan modellerde sonradan değiştirilebilir.")
        self.cfg.block_size = n
        for block in self.blocks:
            block.attn.set_block_size(n)

    def resize_vocab(self, new_size):
        old = self.cfg.vocab_size
        emb = nn.Embedding(new_size, self.cfg.n_embd)
        head = nn.Linear(self.cfg.n_embd, new_size, bias=False)
        nn.init.normal_(emb.weight, std=0.02)
        nn.init.normal_(head.weight, std=0.02)
        emb.weight[:old] = self.tok_emb.weight
        head.weight[:old] = self.head.weight
        if self.cfg.tie_embeddings:
            head.weight = emb.weight
        self.tok_emb, self.head = emb, head
        self.cfg.vocab_size = new_size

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
            w_in, w_out, in_mask, out_scale = block.mlp.flow(rec)
            in_flow = w_in * rec["mlp_in"][None, :] * in_mask[:, None]
            out_flow = w_out * (rec["mlp"] * out_scale)[None, :]
            layer = {
                "attention": rec["attention"].tolist(),
                "mlp": rec["mlp"].tolist(),
                "residual": rec["residual"].tolist(),
                "edges_in": strongest_edges(in_flow.T, max_edges),
                "edges_out": strongest_edges(out_flow.T, max_edges),
            }
            if "router" in rec:
                layer["moe"] = {
                    "experts": block.mlp.n_expert,
                    "size": block.mlp.expert_size,
                    "router": [round(v, 4) for v in rec["router"].tolist()],
                    "selected": rec["selected"].tolist(),
                    "route_all": rec["route_all"].tolist(),
                }
            layers.append(layer)
        head_flow = self.head.weight[top] * records[-1]["final"][None, :]
        return {
            "embedding": records[0]["embedding"].tolist(),
            "layers": layers,
            "kv_groups": self.cfg.n_head // self.cfg.kv_heads,
            "top": top.tolist(),
            "probs": probs,
            "edges_head": strongest_edges(head_flow.T, max_edges),
        }


def strongest_edges(flow, k):
    flat = flow.flatten()
    k = min(k, flat.numel())
    values, idx = torch.topk(flat.abs(), k)
    scale = values[0].item() + 1e-9
    cols = flow.shape[1]
    return [[int(i) // cols, int(i) % cols, round(flat[i].item() / scale, 3)]
            for i, v in zip(idx, values) if v > 0]
