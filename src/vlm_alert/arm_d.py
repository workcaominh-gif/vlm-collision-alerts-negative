"""Arm D: our student R3 as the EYES, the SmolLM2-360M language model (the text model inside SmolVLM2-500M) as the REASONER.

  R3 trunk (VideoMAE-style ViT-S, 16 frames) -> spatio-temporal tokens [B, 8*14*14 = 1568, 384] (kdvn_badas ProbeStudent.tokens; the tubelet grid is
  8 x 14 x 14, read from the code, not assumed) -> token pooling (resampler | avgpool | none) -> 2-layer MLP projector -> SmolLM2 input embeddings (d 960)
  -> [vision tokens][prompt][rationale text]. Two outputs, trained together:
    (a) alert head = attention readout over the final LM states of the vision+prompt prefix only (causal LM: they never see the text) -> 3 classes + risk logit.
        FAST PATH: one prefix forward, no generation. Same readout/labels/loss as arm C2 (c2_train.Readout).
    (b) TEXT: "<what is happening, <= 20 words> -> ALERT|OBSERVE|SILENT", teacher forcing, CE. Generated ON DEMAND only (generate()).
  loss = alert loss + lambda * text CE (lambda 0 = label-only arm; then the text is not even run through the loss).
Stage 1: projector + readout only (trunk, LM frozen). Stage 2: + LoRA on the LM (lora.py) and optionally the last k trunk blocks (default 0: R3's own output
stays bit-identical; `check_trunk()` compares a hash of the trunk weights). LM embeddings are never trained (keeps rare-actor vocabulary).
All defaults marked UNVERIFIED are ours, not from a paper.

Real run (GPU box):  python arm_d.py train --r3-ckpt CKPT --code-dir ./work/code --clips224 ... --rationales rationales.jsonl --stage 1 ...
CPU smoke: smoke_d.py (stub trunk + stub LM, no downloads).
"""
import argparse, hashlib, json, math, random, re, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
import data as D
import lora as L

PROMPT = "Dashcam driving assistant. Describe the hazard and decide SILENT, OBSERVE or ALERT. Answer:"
SEP = " -> "
DECISION_RE = re.compile(r"->\s*(ALERT|OBSERVE|SILENT)\s*$")


# ----------------------------------------------------------------------------- pieces

class TokenPool(nn.Module):
    """[B, N, D] trunk tokens (t-major grid T x H x W) -> [B, n, D]. resampler: learned queries cross-attend; avgpool: adaptive 3-D average pooling; none: pass through."""

    def __init__(self, d, grid, mode="resampler", n_tokens=64, heads=4):
        super().__init__()
        self.mode, self.grid, self.n = mode, tuple(grid), n_tokens
        if mode == "resampler":
            self.q = nn.Parameter(torch.randn(1, n_tokens, d) * 0.02)
            self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
            self.ln = nn.LayerNorm(d)
        elif mode == "avgpool":   # n_tokens must be a product t*h*w that divides the grid; default 64 = 4 x 4 x 4 for 8 x 14 x 14 (adaptive, so 14 -> 4 ok)
            t = min(self.grid[0], 4); s = max(1, int(round((n_tokens / t) ** 0.5))); self.out = (4, 7, 7) if n_tokens == 196 else (t, s, s)   # 196 = 2x2x2 pooling of 8x14x14
        elif mode != "none":
            raise ValueError(mode)

    def n_out(self):
        if self.mode == "none": return int(np.prod(self.grid))
        return self.n if self.mode == "resampler" else int(np.prod(self.out))

    def forward(self, x):
        if self.mode == "none": return x
        if self.mode == "resampler":
            z = self.ln(x)
            o, _ = self.attn(self.q.expand(len(x), -1, -1), z, z)
            return o
        T, H, W = self.grid
        v = x.reshape(len(x), T, H, W, -1).permute(0, 4, 1, 2, 3)
        return F.adaptive_avg_pool3d(v, self.out).flatten(2).transpose(1, 2)


class Readout(nn.Module):
    """c2_train.Readout (learned query attending over all final-layer prefix states -> 3 classes + risk logit); `last` = last-position state only."""

    def __init__(self, d=960, heads=8, mode="attn"):
        super().__init__()
        self.mode = mode
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.cls, self.risk = nn.Linear(d, 3), nn.Linear(d, 1)

    def forward(self, h):
        if self.mode == "last":
            z = self.ln(h[:, -1])
        else:
            z, _ = self.attn(self.q.expand(len(h), -1, -1), h, h)
            z = self.ln(z[:, 0])
        return self.cls(z), self.risk(z).squeeze(-1)


def tensors_hash(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


class ArmD(nn.Module):
    """trunk: object with .tokens(x)->[B,N,Dt], .grid=(T,H,W), .module (nn.Module with the weights), .blocks (list of last blocks for k>0).
    lm: text model (get_input_embeddings(), forward(inputs_embeds=...).last_hidden_state), lm_head_w [V, d] (tied output matrix), tok: tokenizer wrapper."""

    def __init__(self, trunk, lm, lm_head_w, tok, d_lm=960, pool="resampler", n_tokens=64, readout="attn", lora_rank=16, trunk_k=0, extra_dim=0, proj_hidden=None):
        super().__init__()
        self.trunk, self.lm, self.tok, self.trunk_k = trunk, lm, tok, trunk_k
        self.trunk_module = trunk.module   # registered so .to()/state_dict see the trunk weights
        self.lm_head_w = lm_head_w
        self.cfg = dict(d_lm=d_lm, pool=pool, n_tokens=n_tokens, readout=readout, lora_rank=lora_rank, trunk_k=trunk_k, extra_dim=extra_dim)
        for p in trunk.module.parameters(): p.requires_grad = False
        for p in self.lm.parameters(): p.requires_grad = False
        self.trunk_hash0 = tensors_hash(trunk.module)
        self.pool = TokenPool(trunk.dim, trunk.grid, pool, n_tokens)
        h = proj_hidden or d_lm
        self.proj = nn.Sequential(nn.LayerNorm(trunk.dim), nn.Linear(trunk.dim, h), nn.GELU(), nn.Linear(h, d_lm))
        self.extra_proj = nn.Linear(extra_dim, d_lm) if extra_dim else None   # --both-vision: SmolVLM2's own connector tokens [B, M, extra_dim]
        self.readout = Readout(d_lm, mode=readout)
        self.lora_params = []
        if lora_rank:
            self.lora_params, self.n_lora_lin = L.apply_lora(self.lm, lora_rank, 2 * lora_rank)
            for p in self.lora_params: p.requires_grad = False
        self.emb = self.lm.get_input_embeddings()
        self.register_buffer("prompt_ids", torch.tensor(tok.encode(PROMPT)), persistent=False)
        self.stage = 0
        self.set_stage(1)

    # --- schedule
    def set_stage(self, stage):
        self.stage = stage
        for p in self.lora_params: p.requires_grad = stage >= 2
        for b in self.trunk.blocks[len(self.trunk.blocks) - self.trunk_k:] if self.trunk_k else []:
            for p in b.parameters(): p.requires_grad = stage >= 2
        # embeddings and everything else of the LM stay frozen in every stage

    def trainable(self):
        mods = [self.pool, self.proj, self.readout] + ([self.extra_proj] if self.extra_proj is not None else [])
        ps = [p for m in mods for p in m.parameters()]
        return ps, list(self.lora_params if self.stage >= 2 else []), [p for p in self.trunk.module.parameters() if p.requires_grad]

    def train(self, mode=True):
        super().train(mode)
        self.trunk.module.eval()   # frozen trunk stays in eval (no drop-path / dropout) so k=0 is bit-identical
        if mode and self.trunk_k and self.stage >= 2:
            for b in self.trunk.blocks[-self.trunk_k:]: b.train()
        return self

    def check_trunk(self):
        """k = 0: the trunk must be byte-identical to what was loaded (hash of all trunk tensors). Returns (ok, hash)."""
        h = tensors_hash(self.trunk.module)
        return (h == self.trunk_hash0) if self.trunk_k == 0 else None, h

    # --- forward
    def _dt(self): return self.emb.weight.dtype

    def vis_tokens(self, x, extra=None):
        if self.trunk_k and self.stage >= 2 and self.training:
            tok = self.trunk.tokens(x)
        else:
            with torch.no_grad(): tok = self.trunk.tokens(x)
        v = self.proj(self.pool(tok.float()))
        if extra is not None and self.extra_proj is not None:
            v = torch.cat([v, self.extra_proj(extra.float())], 1)
        return v

    def prefix(self, x, extra=None):
        v = self.vis_tokens(x, extra).to(self._dt())
        p = self.emb(self.prompt_ids.to(v.device))[None].expand(len(v), -1, -1)
        return torch.cat([v, p], 1)

    def lm_states(self, emb):
        return self.lm(inputs_embeds=emb, use_cache=False).last_hidden_state

    def fast(self, x, extra=None):
        """FAST PATH: (logits3 [B,3], risk logit [B]) from the vision+prompt prefix, no text."""
        h = self.lm_states(self.prefix(x, extra))
        return self.readout(h.float())

    def forward_train(self, x, tgt_ids=None, tgt_mask=None, extra=None):
        """One LM pass over [prefix][target]; head reads the prefix states only. Returns (logits3, risk, text_ce or None)."""
        pre = self.prefix(x, extra); P = pre.shape[1]
        if tgt_ids is None:
            h = self.lm_states(pre); lg, rk = self.readout(h.float()); return lg, rk, None
        seq = torch.cat([pre, self.emb(tgt_ids)], 1)
        h = self.lm_states(seq)
        lg, rk = self.readout(h[:, :P].float())
        logits = F.linear(h[:, P - 1:-1].float(), self.lm_head_w.float())
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_ids.reshape(-1), reduction="none").reshape(tgt_ids.shape)
        return lg, rk, (ce * tgt_mask).sum() / tgt_mask.sum().clamp(min=1)

    @torch.no_grad()
    def generate(self, x, extra=None, max_new=40):
        """ON-DEMAND text path (greedy, no KV cache: re-runs the LM per new token; UNVERIFIED latency). Returns list[str] and the decision per sample."""
        e = self.prefix(x, extra); ids = [[] for _ in range(len(e))]; done = [False] * len(e)
        for _ in range(max_new):
            h = self.lm_states(e)
            nxt = F.linear(h[:, -1].float(), self.lm_head_w.float()).argmax(-1)
            for i, t in enumerate(nxt.tolist()):
                if not done[i]:
                    if t == self.tok.eos_id: done[i] = True
                    else: ids[i].append(t)
            if all(done): break
            e = torch.cat([e, self.emb(nxt)[:, None]], 1)
        texts = [self.tok.decode(i) for i in ids]
        return texts, [parse_decision(t) for t in texts]

    @torch.no_grad()
    def timed(self, x, extra=None, generate=True):
        """Latency fields (ms, one batch; cuda-synchronised when on GPU): trunk, fast path total, text generation."""
        dev = x.device; sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
        sync(); t0 = time.time(); tok = self.trunk.tokens(x); sync(); t1 = time.time()
        self.fast(x, extra); sync(); t2 = time.time()
        out = dict(trunk_ms=(t1 - t0) * 1e3, fast_path_ms_incl_trunk=(t2 - t1) * 1e3)
        if generate:
            self.generate(x, extra); sync(); out["generate_ms_incl_prefix"] = (time.time() - t2) * 1e3
        return out


def parse_decision(text):
    m = DECISION_RE.search(text.strip())
    return m.group(1) if m else None


def make_target(text, decision):
    return f"{text.strip()}{SEP}{decision}"


# ----------------------------------------------------------------------------- real loaders (GPU box only; not run on the Mac)

class HFTok:
    def __init__(self, t): self.t, self.eos_id = t, t.eos_token_id
    def encode(self, s): return self.t.encode(s, add_special_tokens=False)
    def decode(self, ids): return self.t.decode(ids, skip_special_tokens=True)


class R3Trunk:
    """kdvn_badas.make_model's ProbeStudent: tokens() = patch_embed + pos_embed + all blocks, [B, 1568, 384], grid (8, 14, 14). R3's own FCW head (probe) is NOT used here."""
    grid, dim = (8, 14, 14), 384

    def __init__(self, ckpt, code_dir, dev):
        import kdvn_badas as K
        m = K.make_model(None, dev, code_dir=code_dir)
        print("R3 load_state_dict:", m.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False), flush=True)
        m.net.with_cp = False
        self.module, self.blocks, self._m = m.net, list(m.net.blocks), m
        self.r3 = m   # full model (probe included) kept for the R3-alone column

    def tokens(self, x): return self._m.tokens(x)


def load_smol_text(model_id, dev, dtype=torch.bfloat16):
    """Load SmolVLM2 exactly as arm C does (AutoModelForImageTextToText), keep ONLY the text model (+ tied output matrix), drop tower/connector."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    full = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
    lm = full.model.text_model.to(dev)
    head_w = (full.lm_head.weight if hasattr(full, "lm_head") else lm.get_input_embeddings().weight).detach().to(dev)  # tied with the embeddings (UNVERIFIED; checked on the box by --probe)
    tok = HFTok(AutoProcessor.from_pretrained(model_id).tokenizer)
    del full
    return lm, head_w, tok


def build_real(a, dev):
    trunk = R3Trunk(a.r3_ckpt, a.code_dir, dev)
    lm, hw, tok = load_smol_text(a.lm, dev)
    return ArmD(trunk, lm, hw, tok, pool=a.pool, n_tokens=a.n_tokens, readout=a.readout, lora_rank=a.lora_rank, trunk_k=a.trunk_k,
                extra_dim=960 if a.both_vision else 0).to(dev)


# ----------------------------------------------------------------------------- data

def load_rationales(path):
    """{clip stem: sorted [(end frame, record)]} from rationales.jsonl (rationales.py)."""
    out = {}
    if path and Path(path).exists():
        for l in Path(path).read_text().splitlines():
            if l.strip():
                r = json.loads(l); out.setdefault(r["stem"], []).append((int(r["e"]), r))
    return {k: sorted(v, key=lambda t: t[0]) for k, v in out.items()}


def rationale_for(rats, stem, e, label, tol=4):
    """nearest rationale within `tol` frames whose own label equals the label at this tick (so text and class agree)."""
    best = None
    for e2, r in rats.get(stem, []):
        if abs(e2 - e) <= tol and r["label"] == int(label) and (best is None or abs(e2 - e) < abs(best[0] - e)):
            best = (e2, r)
    return best[1] if best else None


def clip_weights(clips, power=0.0, tail=None, tail_boost=1.0):
    """Sampling weight per clip: inverse hazard-type frequency ** power (power 0 = uniform) x tail_boost for clips whose hazard/time-of-day is in `tail`."""
    from collections import Counter
    key = [c.get("hazard") or "none" for c in clips]
    cnt = Counter(key); H = len(cnt)
    w = np.array([(len(clips) / (cnt[k] * H)) ** power for k in key], dtype=float)
    if tail:
        w = w * np.array([tail_boost if (c.get("hazard") in tail or c.get("tod_tag") in tail) else 1.0 for c in clips])
    return w / w.sum()


def window_batch(S, clips_ends, dev, train=False):
    arrs = {}
    x = np.stack([S._window(arrs.setdefault(c["array"], np.load(c["array"], mmap_mode="r")), e) for c, e in clips_ends])
    return S.prep(torch.from_numpy(x).to(dev), train=train)


def pad_targets(model, texts, dev, max_len=48):
    ids = [(model.tok.encode(t)[: max_len - 1] + [model.tok.eos_id]) for t in texts]
    L_ = max(len(i) for i in ids)
    t = torch.full((len(ids), L_), model.tok.eos_id, dtype=torch.long); m = torch.zeros(len(ids), L_)
    for j, i in enumerate(ids): t[j, : len(i)] = torch.tensor(i); m[j, : len(i)] = 1
    return t.to(dev), m.to(dev)


# ----------------------------------------------------------------------------- scoring (fast path)

@torch.no_grad()
def raw_scores(model, S, clips, dev, stride_normal=2, event_stride=1, bs=16):
    """{clip array: (ticks [n], logits3 [n,3], risk logit [n])}; ticks = window end frames (every frame of event clips, every `stride_normal` of normals; last included)."""
    model.eval(); out = {}
    for c in clips:
        step = event_stride if c.get("cls", "crash" if c["label"] else "normal") != "normal" else stride_normal
        ends = list(range(c["frames"] - 1, S.FRAMES - 2, -step))[::-1]
        L3, R = [], []
        for s in range(0, len(ends), bs):
            x = window_batch(S, [(c, e) for e in ends[s:s + bs]], dev)
            lg, rk = model.fast(x); L3.append(lg.float().cpu().numpy()); R.append(rk.float().cpu().numpy())
        out[c["array"]] = (np.array(ends), np.concatenate(L3), np.concatenate(R))
    return out


def to_vn_scores(raw, clips, variant):
    """-> {clip id: (times, risks)} in the format of vn_finetune.score_clips / vn_test_aplus score files."""
    out = {}
    for c in clips:
        e, lg, rk = raw[c["array"]]
        out[c["id"]] = ([float(c["times"][i]) for i in e], [float(v) for v in D.to_score(lg, rk, variant)])
    return out


def to_frame_scores(raw, clips, variant):
    """-> {array: per-frame risk [F]} for data.scoring_as_student (Nexar dev), zero where no window ends."""
    out = {}
    for c in clips:
        e, lg, rk = raw[c["array"]]
        r = np.zeros(c["frames"]); r[e] = D.to_score(lg, rk, variant); out[c["array"]] = r
    return out


# ----------------------------------------------------------------------------- training

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"], nargs="?", default="train")
    ap.add_argument("--r3-ckpt"); ap.add_argument("--code-dir", default="./work/code")
    ap.add_argument("--lm", default=C.PRIMARY, help="SmolVLM2 checkpoint; ONLY its text model is used (arm C loads the same weights)")
    ap.add_argument("--clips224", default=C.CLIPS224); ap.add_argument("--vn-cache", default=None, help="VN clips cache (vn_finetune cache); manifest split=train only")
    ap.add_argument("--vn-manifest", default=None)
    ap.add_argument("--rationales", default=None); ap.add_argument("--out", required=True); ap.add_argument("--name", default="armD")
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2]); ap.add_argument("--init", default=None, help="stage-1 checkpoint to continue from (stage 2)")
    ap.add_argument("--pool", default="resampler", choices=["resampler", "avgpool", "none"]); ap.add_argument("--n-tokens", type=int, default=64)
    ap.add_argument("--readout", default="attn", choices=["attn", "last"])
    ap.add_argument("--lora-rank", type=int, default=16); ap.add_argument("--trunk-k", type=int, default=0)
    ap.add_argument("--both-vision", action="store_true", help="also feed SmolVLM2's own connector tokens (frame-emb-dir from extract_llm.py)")
    ap.add_argument("--frame-emb-dir", default=None)
    ap.add_argument("--lam", type=float, default=1.0, help="text CE weight; 0 = label-only arm")
    ap.add_argument("--hazard-tag", action="store_true", help="prefix the target with [hazard type] (aux hazard token; tail lever)")
    ap.add_argument("--balance-power", type=float, default=0.0, help="inverse hazard-frequency sampling power; 0 = off (tail lever)")
    ap.add_argument("--tail-boost", type=float, default=1.0); ap.add_argument("--tail-set", default="bicycle,pedestrian,other,animal,night,rain")
    ap.add_argument("--lr-proj", type=float, default=1e-3); ap.add_argument("--lr-lora", type=float, default=2e-4); ap.add_argument("--lr-trunk", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--per-clip", type=int, default=6); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ls", type=float, default=0.1); ap.add_argument("--cw-power", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=2); ap.add_argument("--max-minutes", type=float, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--model-obj", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed)
    import eval_real as ER
    from train import class_weights
    S = C.student(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = build_real(a, dev) if a.model_obj is None else __import__(a.model_obj, fromlist=["build"]).build(a, dev)   # model_obj: smoke hook (stub model)
    if a.init:
        sd = torch.load(a.init, map_location="cpu"); model.load_state_dict(sd["state"], strict=False)
    model.set_stage(a.stage)
    tr, va = ER.load_train_dev(S, a, rng)
    rats = load_rationales(a.rationales) if a.lam > 0 else {}
    lab = [D.frame_labels(c) for c in tr]; rsk = [D.risk_target(y) for y in lab]
    cw, _ = class_weights(lab, a.cw_power); cw = cw.to(dev)
    tail = set(a.tail_set.split(",")) if a.tail_boost != 1.0 else None
    pw = clip_weights(tr, a.balance_power, tail, a.tail_boost)
    hp, lp, tp = model.trainable()
    groups = [dict(params=hp, lr=a.lr_proj, weight_decay=0.01)] + ([dict(params=lp, lr=a.lr_lora, weight_decay=0.0)] if lp else []) + ([dict(params=tp, lr=a.lr_trunk, weight_decay=0.0)] if tp else [])
    opt = torch.optim.AdamW(groups); base = [g["lr"] for g in groups]
    n_tr = sum(p.numel() for g in groups for p in g["params"])
    steps = a.epochs * math.ceil(len(tr) * a.per_clip / a.batch); step = 0
    print(f"arm D stage {a.stage}: trainable {n_tr / 1e6:.2f}M (proj/readout {sum(p.numel() for p in hp) / 1e6:.2f}M, LoRA {sum(p.numel() for p in lp) / 1e6:.2f}M, trunk blocks {sum(p.numel() for p in tp) / 1e6:.2f}M) | train clips {len(tr)} lam {a.lam}", flush=True)
    best, log, t_start = dict(score=-1.0), [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); samples = []
        n_per = a.per_clip * len(tr)
        for i in np.random.default_rng(a.seed + ep).choice(len(tr), size=n_per, p=pw):
            ok = np.nonzero(lab[i] >= 0)[0]
            if a.lam > 0 and rats:
                ok = [e for e in ok if rationale_for(rats, Path(tr[i]["array"]).stem, e, lab[i][e]) is not None]
            if len(ok): samples.append((int(i), int(rng.choice(list(ok)))))
        rng.shuffle(samples); run = [0.0, 0.0]; n = 0
        for b in range(0, len(samples), a.batch):
            part = samples[b:b + a.batch]
            x = window_batch(S, [(tr[i], e) for i, e in part], dev, train=True)
            y = torch.tensor([lab[i][e] for i, e in part], device=dev); r = torch.tensor([rsk[i][e] for i, e in part], device=dev)
            tgt = msk = None
            if a.lam > 0 and rats:
                texts = []
                for i, e in part:
                    rr = rationale_for(rats, Path(tr[i]["array"]).stem, e, lab[i][e])
                    t = (f"[{rr['hazard']}] " if a.hazard_tag and rr.get("hazard") else "") + rr["text"]
                    texts.append(make_target(t, C.CLASSES[int(lab[i][e])]))
                tgt, msk = pad_targets(model, texts, dev)
            for g, lr0 in zip(opt.param_groups, base):
                g["lr"] = lr0 * min(1.0, (step + 1) / 30) * 0.5 * (1 + math.cos(math.pi * step / steps))
            lg, rk, tce = model.forward_train(x, tgt, msk)
            la = F.cross_entropy(lg, y, weight=cw, label_smoothing=a.ls)
            m = r >= 0
            if m.any(): la = la + F.binary_cross_entropy_with_logits(rk[m], r[m].float())
            loss = la + (a.lam * tce if tce is not None and a.lam > 0 else 0.0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0); opt.step(); step += 1
            run[0] += float(la); run[1] += float(tce) if tce is not None else 0.0; n += 1
        ok_trunk, h = model.check_trunk()
        assert ok_trunk in (True, None), "R3 trunk changed with trunk_k=0"
        sc = ER.select_scores(model, S, va, dev)   # {variant: selection score} on DEV only (Nexar val + VN val); never test
        row = dict(epoch=ep, align_loss=round(run[0] / max(n, 1), 4), text_ce=round(run[1] / max(n, 1), 4), minutes=round((time.time() - t0) / 60, 2), trunk_unchanged=ok_trunk, **{k: round(v, 4) for k, v in sc.items()})
        for v, s in sc.items():
            if s > best["score"]:
                best = dict(score=s, epoch=ep, variant=v)
                state = {k: t for k, t in model.state_dict().items() if (not k.startswith(("trunk_module.", "lm.")) and k != "prompt_ids") or k.split(".")[-1] in ("A", "B") or (a.trunk_k and k.startswith("trunk_module."))}
                torch.save(dict(state=state, variant=v, epoch=ep, args=vars(a), cfg=model.cfg, locked=True, trunk_hash=h, r3_ckpt=a.r3_ckpt), out / f"{a.name}.pt")
        log.append(row); print(json.dumps(row), "| best", best, flush=True)
        if a.patience and ep - best["epoch"] >= a.patience: break
        if (time.time() - t_start) / 60 > a.max_minutes: print("time budget reached", flush=True); break
    (out / f"{a.name}.json").write_text(json.dumps(dict(best=best, log=log, args=vars(a)), indent=1))
    print("LOCKED", best, flush=True)


if __name__ == "__main__":
    main()
