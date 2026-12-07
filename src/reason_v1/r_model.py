"""Arm R model: kd_vn trunk (frozen) + ITS OWN heat map -> HeatFuse -> resampler(64) -> projector -> SmolLM2-360M + LoRA r16 -> structured text.
  trunk tokens [B,1568,384] (8x14x14), heat [B,14,14] (>= 0; kd_vn analytic map = edge/export/heat.py candidate_maps, the same map the app draws; the culprit-heat retrain only swaps the checkpoint)
  HeatFuse (a) heat-weighted POOLING: hot token = sum_cells softmax(heat/tau) * tokens (time-averaged) + peak-cell (x,y) embedding; context token = plain mean;
            (b) heat CHANNEL: every trunk token (LN) + Linear(1->384)(normalised heat of its cell), then the resampler (64 learned queries) reads them.
  visual prefix = [hot, context, 64 resampler tokens] -> 2-layer MLP projector -> LM input embeddings; then the fixed prompt; then the target text (teacher forcing, CE on the target only).
  use_heat=False (ablation): heat = None -> uniform weights, zero channel, no coordinates.
LM + trunk frozen, LM embeddings never trained, trunk hash checked at save. Overlay-keyframe variant: not built (BADAS's own ablation says overlays hurt; docs/badas_reasoning_notes).
"""
import importlib.util, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import common as K
import arm_d as AD      # reused from eval/fcw/vlm_alert: TokenPool, tensors_hash, HFTok, load_smol_text
import lora as L

PROMPT = "Dashcam driving assistant. Name the hazard, where it is, what it does, why it is dangerous, and the advice. Answer:"


class HeatFuse(nn.Module):
    def __init__(self, d, grid=(8, 14, 14), tau=0.3):
        super().__init__()
        self.grid, self.tau = grid, tau
        self.ln = nn.LayerNorm(d); self.hchan = nn.Linear(1, d); self.coord = nn.Linear(2, d); self.hot_ln = nn.LayerNorm(d)
        nn.init.zeros_(self.hchan.weight); nn.init.zeros_(self.hchan.bias)   # starts as the plain trunk tokens

    def forward(self, tok, heat):
        B, N, D = tok.shape; T, H, W = self.grid; cells = H * W
        t5 = tok.reshape(B, T, cells, D)
        if heat is None:
            hn = torch.zeros(B, cells, device=tok.device, dtype=tok.dtype); xy = torch.zeros(B, 2, device=tok.device, dtype=tok.dtype)
            w = torch.full((B, cells), 1.0 / cells, device=tok.device, dtype=tok.dtype)
        else:
            h = heat.reshape(B, cells).float(); hn = h / h.amax(1, keepdim=True).clamp_min(1e-6)
            w = torch.softmax(hn / self.tau, 1)   # heat-weighted pooling weights (tau is ours: U)
            pk = hn.argmax(1); xy = torch.stack([(pk % W).float() / (W - 1), (pk // W).float() / (H - 1)], 1)
        base = self.ln(tok) + self.hchan(hn[:, None, :, None].expand(B, T, cells, 1).reshape(B, N, 1))
        pooled = t5.mean(1)                                            # [B, cells, D] time-averaged tokens
        hot = self.hot_ln((w[..., None] * pooled).sum(1) + self.coord(xy)); ctx = self.hot_ln(pooled.mean(1))
        return base, torch.stack([hot, ctx], 1)


class ArmR(nn.Module):
    """trunk: .tokens(x) -> [B,1568,384], .heat(tok) -> [B,14,14], .module (nn.Module), .dim, .grid. lm: text model; lm_head_w [V,d]; tok: tokenizer wrapper (encode/decode/eos_id)."""

    def __init__(self, trunk, lm, lm_head_w, tok, d_lm=960, n_tokens=64, lora_rank=16, use_heat=True):
        super().__init__()
        self.trunk, self.lm, self.tok, self.use_heat = trunk, lm, tok, use_heat
        self.trunk_module = trunk.module; self.lm_head_w = lm_head_w
        self.cfg = dict(d_lm=d_lm, n_tokens=n_tokens, lora_rank=lora_rank, use_heat=use_heat)
        for p in trunk.module.parameters(): p.requires_grad = False
        for p in lm.parameters(): p.requires_grad = False
        self.trunk_hash0 = AD.tensors_hash(trunk.module)
        self.fuse = HeatFuse(trunk.dim, trunk.grid); self.pool = AD.TokenPool(trunk.dim, trunk.grid, "resampler", n_tokens)
        self.proj = nn.Sequential(nn.LayerNorm(trunk.dim), nn.Linear(trunk.dim, d_lm), nn.GELU(), nn.Linear(d_lm, d_lm))
        self.lora_params = []
        if lora_rank:
            self.lora_params, self.n_lora_lin = L.apply_lora(self.lm, lora_rank, 2 * lora_rank)
        self.emb = lm.get_input_embeddings()
        self.register_buffer("prompt_ids", torch.tensor(tok.encode(PROMPT)), persistent=False)

    def trainable(self):
        head = [p for m in (self.fuse, self.pool, self.proj) for p in m.parameters()]
        return head, list(self.lora_params)

    def train(self, mode=True):
        super().train(mode); self.trunk.module.eval(); return self

    def check_trunk(self):
        h = AD.tensors_hash(self.trunk.module); return h == self.trunk_hash0, h

    def sees(self, x):
        """-> (visual embeddings [B, 2+n, d_lm], heat [B,14,14] or None). Trunk + heat under no_grad."""
        with torch.no_grad():
            tok = self.trunk.tokens(x).float(); heat = self.trunk.heat(tok) if self.use_heat else None
        base, hc = self.fuse(tok, heat)
        return self.proj(torch.cat([hc, self.pool(base)], 1)), heat

    def prefix(self, x):
        v, heat = self.sees(x); v = v.to(self.emb.weight.dtype)
        return torch.cat([v, self.emb(self.prompt_ids.to(v.device))[None].expand(len(v), -1, -1)], 1), heat

    def states(self, e): return self.lm(inputs_embeds=e, use_cache=False).last_hidden_state

    def text_loss(self, x, tgt_ids, tgt_mask):
        pre, _ = self.prefix(x); P = pre.shape[1]
        h = self.states(torch.cat([pre, self.emb(tgt_ids)], 1))
        logits = F.linear(h[:, P - 1:-1].float(), self.lm_head_w.float())
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_ids.reshape(-1), reduction="none").reshape(tgt_ids.shape)
        return (ce * tgt_mask).sum() / tgt_mask.sum().clamp(min=1)

    @torch.no_grad()
    def generate(self, x, max_new=80):
        """greedy; no KV cache (re-runs the LM per token: latency pessimistic, U). -> (texts, heat maps or None)."""
        e, heat = self.prefix(x); ids = [[] for _ in range(len(e))]; done = [False] * len(e)
        for _ in range(max_new):
            nxt = F.linear(self.states(e)[:, -1].float(), self.lm_head_w.float()).argmax(-1)
            for i, t in enumerate(nxt.tolist()):
                if not done[i]:
                    if t == self.tok.eos_id: done[i] = True
                    else: ids[i].append(t)
            if all(done): break
            e = torch.cat([e, self.emb(nxt)[:, None]], 1)
        return [self.tok.decode(i) for i in ids], heat

    @torch.no_grad()
    def timed(self, x):
        import time
        sync = (lambda: torch.cuda.synchronize()) if x.device.type == "cuda" else (lambda: None)
        sync(); t0 = time.time(); self.trunk.tokens(x); sync(); t1 = time.time(); self.prefix(x); sync(); t2 = time.time(); txt, _ = self.generate(x); sync(); t3 = time.time()
        return dict(trunk_ms=(t1 - t0) * 1e3, trunk_heat_fuse_prefix_ms=(t2 - t1) * 1e3, generate_ms_incl_prefix=(t3 - t2) * 1e3, new_tokens=max(len(self.tok.encode(t)) for t in txt))


def pad_targets(model, texts, dev, max_len=110):
    ids = [(model.tok.encode(t)[: max_len - 1] + [model.tok.eos_id]) for t in texts]; n = max(len(i) for i in ids)
    t = torch.full((len(ids), n), model.tok.eos_id, dtype=torch.long); m = torch.zeros(len(ids), n)
    for j, i in enumerate(ids): t[j, :len(i)] = torch.tensor(i); m[j, :len(i)] = 1
    return t.to(dev), m.to(dev)


# ----------------------------------------------------------------------------- real loaders (GPU box only)
class KdvnTrunk:
    """kd_vn (fcw_student.Student, VideoMAEv2 ViT-S; ckpt = plain Student state dict, `net.*`) or the culprit-heat retrain (SAME format, see a sibling worktree eval/fcw/culprit/model.py:
    the heat is kd_vn's own analytic map, no new parameters), so `--trunk-ckpt` is the only switch. tokens() = patch_embed + pos_embed + all blocks (same as culprit HeatStudent.tokens)."""
    grid, dim = (8, 14, 14), 384

    def __init__(self, ckpt, dev, code_dir=K.P["code_dir"], heat_py=K.P["heat_py"]):
        import fcw_student as S
        st = S.Student(None, code_dir=code_dir, drop_path=0.0)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        for k in ("module", "model", "state_dict"):
            if isinstance(sd, dict) and k in sd: sd = sd[k]
        r = st.load_state_dict({(k if k.startswith("net.") else "net." + k): v for k, v in sd.items()}, strict=False)
        print("trunk load:", len(r.missing_keys), "missing", len(r.unexpected_keys), "unexpected", r.missing_keys[:3], flush=True)   # expect 0 missing (U: checked on the box)
        assert not r.missing_keys, "kd_vn checkpoint does not match Student"
        self.st = st.to(dev).eval(); self.module = self.st.net; self.module.with_cp = False; self.blocks = list(self.module.blocks)
        spec = importlib.util.spec_from_file_location("edge_export_heat", heat_py); self._heat = importlib.util.module_from_spec(spec); spec.loader.exec_module(self._heat)

    def tokens(self, x):
        n = self.module; t = n.patch_embed(x)
        if n.pos_embed is not None: t = t + n.pos_embed.type_as(t).to(t.device).detach()
        t = n.pos_drop(t)
        for b in n.blocks: t = b(t)
        return t

    def heat(self, tok):
        with torch.autocast(tok.device.type, enabled=False):
            return self._heat.candidate_maps(self.module, tok.float(), None, ["analytic"])["analytic"]


def build_real(a, dev):
    trunk = KdvnTrunk(a.trunk_ckpt, dev)
    lm, hw, tok = AD.load_smol_text(a.lm, dev)
    return ArmR(trunk, lm, hw, tok, n_tokens=a.n_tokens, lora_rank=a.lora_rank, use_heat=not a.no_heat).to(dev)
