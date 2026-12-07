"""Cache frozen vision-tower features for every Nexar clip of the existing clips224 cache (fcw_student.build_cache output:
16+ frames at 8 fps, 224 px squashed, the SAME pixels R3 sees). One feature file per clip, resumable (done clips are skipped).
Per frame we keep 1 mean token + a g x g average-pooled grid of the patch tokens: [F, 1 + g*g, D] fp16 (~26 KB/frame at g=4, D=768).

  python extract.py --model HuggingFaceTB/SmolVLM2-500M-Video-Instruct --clips224 ./work/ramp/clips224 --out ./work/ramp/vlm_feat
  --model stub : tiny random conv tower for the CPU smoke test (smoke.py).
The model id must load: any failure raises (no silent fallback). Supported towers: Idefics3/SmolVLM (`vision_model`) and other models whose HF class exposes `vision_model`/`vision_tower` without remote code
(CLS token dropped when the token count is not a square). Qwen-VL towers need window-attention inputs: NotImplementedError.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import config as C


class StubTower(torch.nn.Module):
    """16 px patchify + one linear layer: 224 px -> 196 tokens of 64-d. Deterministic (seeded), CPU-cheap."""

    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = torch.nn.Parameter(torch.randn(3 * 16 * 16, 64, generator=g) / 16, requires_grad=False)
        # same attribute names as the SigLIP tower so finetune.py's smoke test can unfreeze 'the last blocks'
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList(torch.nn.Linear(64, 64) for _ in range(3))
        self.post_layernorm = torch.nn.LayerNorm(64)

    def forward(self, pixel_values):
        x = F.unfold(pixel_values, 16, stride=16).transpose(1, 2)  # B x N x 768
        h = torch.tanh(x @ self.w)
        for l in self.encoder.layers:
            h = h + torch.tanh(l(h))
        return self.post_layernorm(h)


def load_tower(model_id, device, dtype):
    """-> (callable pixel_values[B,3,H,W] -> tokens[B,N,D], mean, std, n_params)"""
    if model_id == "stub":
        t = StubTower().to(device)
        object.__setattr__(t, "tower", t)  # plain attribute (not a registered child)
        return t, t.mean, t.std, sum(p.numel() for p in t.parameters())
    from transformers import AutoImageProcessor, AutoModel, AutoModelForImageTextToText

    last = None
    full = None
    for cls in (AutoModelForImageTextToText, AutoModel):
        try:
            full = cls.from_pretrained(model_id, torch_dtype=dtype)
            break
        except Exception as e:  # noqa: BLE001 - try the next class, raise below with both errors
            last = e if last is None else RuntimeError(f"{last!r} | {e!r}")
    if full is None:
        raise RuntimeError(f"cannot load {model_id}: {last}")
    tower = None
    for path in ("model.vision_model", "vision_model", "model.vision_tower", "vision_tower"):
        obj = full
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            tower = obj
            break
        except AttributeError:
            continue
    if tower is None:
        raise NotImplementedError(f"{model_id}: no `vision_model`/`vision_tower` attribute (Qwen-VL style towers are not supported here)")
    n_params = sum(p.numel() for p in tower.parameters())
    tower = tower.to(device).eval()
    del full
    proc = AutoImageProcessor.from_pretrained(model_id)
    mean, std = tuple(proc.image_mean), tuple(proc.image_std)

    def run(pixel_values):
        out = tower(pixel_values=pixel_values)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    run.tower = tower
    return run, mean, std, n_params


def pool_tokens(tok, g):
    """[B, N, D] -> [B, 1 + g*g, D]: mean token + g x g grid (a leading CLS token is dropped when N is not a square)."""
    B, N, D = tok.shape
    s = int(round(N ** 0.5))
    if s * s != N:
        tok = tok[:, 1:]
        s = int(round((N - 1) ** 0.5))
        assert s * s == N - 1, f"token count {N} is not square (+CLS)"
    grid = F.adaptive_avg_pool2d(tok.transpose(1, 2).reshape(B, D, s, s), g).flatten(2).transpose(1, 2)
    return torch.cat([tok.mean(1, keepdim=True), grid], 1)


@torch.no_grad()
def encode(run, frames_u8, mean, std, res, grid, device, dtype, batch):
    """frames uint8 [F,224,224,3] -> fp16 [F, 1+g*g, D]"""
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames_u8), batch):
        x = torch.from_numpy(np.ascontiguousarray(frames_u8[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 255
        if res != x.shape[-1]:
            x = F.interpolate(x, size=(res, res), mode="bicubic", align_corners=False).clamp(0, 1)
        tok = run(((x - m) / s).to(dtype))
        out.append(pool_tokens(tok.float(), grid).half().cpu())
    return torch.cat(out).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.PRIMARY)
    ap.add_argument("--clips224", default=C.CLIPS224)
    ap.add_argument("--out", default=C.FEAT_DIR)
    ap.add_argument("--parts", default="train,val,test-public,test-private")
    ap.add_argument("--res", type=int, default=224, help="tower input size; the 224 cache is bicubic-upsampled above that")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N clips per part")
    a = ap.parse_args(argv)
    S = C.student()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    t0 = time.time()
    run, mean, std, n_params = load_tower(a.model, dev, dtype)
    print(f"tower {a.model} loaded in {time.time() - t0:.0f}s, params {n_params / 1e6:.1f}M, mean/std {mean}/{std}", flush=True)
    meta_f = out / "feat_meta.json"
    want = dict(model=a.model, res=a.res, grid=a.grid)
    if meta_f.exists():
        old = json.loads(meta_f.read_text())
        if any(old.get(k) != v for k, v in want.items()):
            raise SystemExit(f"{out} already holds features for {({k: old.get(k) for k in want})}, not {want}: use another --out")
    frames_done, started, d_out = 0, time.time(), None

    def write_meta(fps):
        meta_f.write_text(json.dumps(dict(want, d=int(d_out), k_tokens=1 + a.grid ** 2, tower_params_m=round(n_params / 1e6, 1),
                                          frames_per_s=fps, dtype=str(dtype))))

    for part in a.parts.split(","):
        clips = S.load_cache(a.clips224, part)
        if a.limit:
            clips = clips[: a.limit]
        print(f"{part}: {len(clips)} clips", flush=True)
        for j, c in enumerate(clips):
            stem = Path(c["array"]).stem
            dst = out / f"{stem}.npy"
            if dst.exists():
                continue
            frames = np.load(c["array"], mmap_mode="r")[: c["frames"]]
            feat = encode(run, frames, mean, std, a.res, a.grid, dev, dtype, a.batch)
            if d_out is None:
                d_out = feat.shape[-1]
                write_meta(None)
            tmp = out / f"{stem}.tmp.npy"
            np.save(tmp, feat)
            tmp.rename(dst)
            meta = {k: v for k, v in c.items() if k != "array"}
            (out / f"{stem}.json.tmp").write_text(json.dumps(meta))
            (out / f"{stem}.json.tmp").rename(out / f"{stem}.json")
            frames_done += len(feat)
            if j % 50 == 0:
                print(f"  {part} {j}/{len(clips)}  {frames_done / (time.time() - started):.0f} frames/s", flush=True)
    secs = time.time() - started
    if d_out is not None:
        write_meta(round(frames_done / max(secs, 1e-9), 1) if frames_done else None)
    print(f"done: {frames_done} frames this run in {secs / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
