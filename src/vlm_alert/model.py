"""Causal temporal head over frozen vision-tower tokens: per-frame attentive pooling -> banded causal transformer
(each frame sees the previous `window`-1 frames, like R3's 16-frame window) -> per-frame 3-class logits (SILENT /
OBSERVE / ALERT) and one risk logit. ~1-2 M parameters for d=256. The vision tower is NOT in here (extract.py caches it)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads, window, drop):
        super().__init__()
        self.h, self.window = heads, window
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.rel = nn.Parameter(torch.zeros(heads, window))  # learned bias by frame distance (0 = this frame)
        self.drop = nn.Dropout(drop)

    def bias(self, T, device):
        i = torch.arange(T, device=device)
        dist = i[:, None] - i[None, :]
        allowed = (dist >= 0) & (dist < self.window)
        b = self.rel[:, dist.clamp(0, self.window - 1)]
        return b.masked_fill(~allowed, float("-inf"))  # [H, T, T]

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias(T, x.device).to(q.dtype).unsqueeze(0))
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.ln2(x)))


class AlertHead(nn.Module):
    def __init__(self, d_in, k_tokens, d=256, layers=2, heads=4, window=16, drop=0.1, in_drop=0.1, token_sel="all"):
        super().__init__()
        self.cfg = dict(d_in=d_in, k_tokens=k_tokens, d=d, layers=layers, heads=heads, window=window, drop=drop, in_drop=in_drop, token_sel=token_sel)
        # cached tokens = [mean, 4x4 grid...]: `mean` keeps only the mean token, `grid` drops it, `all` keeps both
        self.sel = {"all": slice(0, k_tokens), "mean": slice(0, 1), "grid": slice(1, k_tokens)}.get(token_sel) or slice(*(int(v) for v in token_sel.split(":")))   # or "a:b"
        k_tokens = len(range(k_tokens)[self.sel])
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(in_drop), nn.Linear(d_in, d))
        self.tok_pos = nn.Parameter(torch.zeros(1, k_tokens, d))
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)
        self.blocks = nn.ModuleList(Block(d, heads, window, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Linear(d, 3)
        self.risk = nn.Linear(d, 1)

    def forward(self, x):
        """x: [B, T, K, D_in] (fp16/fp32 cached tokens) -> logits [B, T, 3], risk logit [B, T]."""
        x = x[:, :, self.sel]
        B, T, K, _ = x.shape
        z = self.inp(x.float()).reshape(B * T, K, -1) + self.tok_pos
        f, _ = self.pool(self.query.expand(B * T, -1, -1), z, z)
        h = f.reshape(B, T, -1)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return self.cls(h), self.risk(h).squeeze(-1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
