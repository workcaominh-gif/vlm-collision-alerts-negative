"""Arm C ("LLM-body"): keep the WHOLE SmolVLM2 (vision tower + connector + SmolLM2 language model), no text generation.
For every tick (= every frame e of a clip; the window is the 16 frames ending at e, R3's index padding at the clip start) run ONE forward pass over
[chat-template prompt + the window's 16 frames as the model's own VIDEO format (processor.apply_chat_template with a {"type":"video"} entry, 64 image tokens per
frame at 512 px)] and cache, per tick, 4 vectors of size 960 (fp16): last-position hidden state and the mean over the image-token positions, each from
the last layer and from the middle layer (16 of 32). Output layout = extract.py's ([F, K=4, D=960] + feat_meta.json), so train.py / evaluate.py run unchanged.
The template token ids are identical for every window (fixed frame timestamps 0..15 at 8 fps), so they are built ONCE by the real processor; the per-frame image
embeddings (tower + connector, computed once per frame) are spliced into the image-token slots. `--verify` checks this splice against the model's native
forward (processor pixel_values -> model(...)) on a few windows and prints the max difference.
  python extract_llm.py --clips224 ./work/clips224 --out ./work/llm_feat --parts train,val [--verify]
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import config as C

PROMPT = "You are a dashcam driving assistant. Look at the road and answer yes or no: will a collision happen in the next few seconds?"
MID_LAYER = 16
W = 16


def build_template(proc, frames_u8):
    msgs = [{"role": "user", "content": [{"type": "video", "path": "x.mp4"}, {"type": "text", "text": PROMPT}]}]
    txt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    meta = [dict(fps=8.0, total_num_frames=W, duration=W / 8.0, frames_indices=list(range(W)))]
    out = proc(text=txt, videos=[[x for x in frames_u8[:W]]], return_tensors="pt", do_sample_frames=False, video_metadata=meta)
    return txt, out


@torch.no_grad()
def frame_embeds(model, frames_u8, dev, bs=24):
    """uint8 [F,224,224,3] -> connector outputs [F, 64, 960] (bf16): 224 -> 512 bicubic, SigLIP mean/std 0.5."""
    outs = []
    for i in range(0, len(frames_u8), bs):
        x = torch.from_numpy(np.ascontiguousarray(frames_u8[i:i + bs])).to(dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(512, 512), mode="bicubic", align_corners=False).clamp(0, 1)
        x = ((x - 0.5) / 0.5).to(torch.bfloat16)[None]                       # [1, n, 3, 512, 512]
        outs.append(_feats(model, x))
    return torch.cat(outs)


def _feats(model, x):
    r = model.model.get_image_features(pixel_values=x)
    r = r.pooler_output if hasattr(r, "pooler_output") else r
    if isinstance(r, (tuple, list)):   # transformers 5: one [64, 960] tensor per image
        r = torch.cat([t.reshape(-1, t.shape[-1]) for t in r])
    return r.reshape(-1, 64, r.shape[-1])   # [n_images * 64 tokens, 960] -> [n_images, 64, 960]


@torch.no_grad()
def window_forward(model, ids, img_pos, emb_table, fe, ends, dev, pooled=False):
    """fe: [F,64,960] frame embeds of one clip, ends: list of tick indices -> [len(ends), 4, 960] fp16
    (pooled=True: [len(ends), 82, 960] final-layer states: last position, mean of the text positions, 16 per-frame means, 16 x 4 quadrant means)."""
    outs = []
    for s in range(0, len(ends), 12):
        part = ends[s:s + 12]
        idx = torch.tensor([[max(0, e - W + 1 + j) for j in range(W)] for e in part], device=dev)   # R3's padded window
        e = emb_table[ids].unsqueeze(0).repeat(len(part), 1, 1)                                     # [B, L, 960]
        e[:, img_pos] = fe[idx].reshape(len(part), -1, fe.shape[-1]).to(e.dtype)
        o = model.model.text_model(inputs_embeds=e, output_hidden_states=True, use_cache=False)
        hs = o.hidden_states
        if pooled:
            h = hs[-1]
            txt = torch.ones(h.shape[1], dtype=torch.bool, device=h.device); txt[img_pos] = False
            im = h[:, img_pos].reshape(len(part), W, 8, 8, -1)
            quad = im.reshape(len(part), W, 2, 4, 2, 4, -1).mean((3, 5)).reshape(len(part), W * 4, -1)
            outs.append(torch.cat([h[:, -1:], h[:, txt].mean(1, keepdim=True), im.mean((2, 3)), quad], 1).half().cpu())
            continue
        v = []
        for li in (len(hs) - 1, MID_LAYER):
            h = hs[li]
            v += [h[:, -1], h[:, img_pos].mean(1)]
        outs.append(torch.stack(v, 1).half().cpu())
    return torch.cat(outs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.PRIMARY)
    ap.add_argument("--clips224", default=C.CLIPS224)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="train,val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--pooled", action="store_true", help="82 pooled final-layer tokens per tick instead of the 4 vectors (attention-pool readout)")
    ap.add_argument("--frame-emb-dir", default=None, help="cache of per-frame connector outputs [F,64,960] fp16 (written if missing, read if present)")
    ap.add_argument("--lora", default=None, help="LoRA state from c2_train.py to apply to the language model before extracting")
    a = ap.parse_args(argv)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dev = torch.device("cuda")
    S = C.student()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    proc = AutoProcessor.from_pretrained(a.model)
    if a.lora:
        import lora as L
        L.apply_lora(model.model.text_model)
        print("lora load:", model.model.text_model.load_state_dict(torch.load(a.lora)["lora"], strict=False).unexpected_keys[:2], flush=True)
        model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    first = S.load_cache(a.clips224, "val")[0]
    fr0 = np.load(first["array"])
    txt, nat = build_template(proc, fr0)
    ids = nat["input_ids"][0].to(dev)
    img_pos = (ids == model.config.image_token_id).nonzero().squeeze(-1)
    assert len(img_pos) == W * 64, len(img_pos)
    emb = model.model.text_model.get_input_embeddings()
    class T:  # indexable wrapper: emb_table[ids]
        def __getitem__(self, k): return emb(k)
    emb_table = T()
    print(f"model params {n_params / 1e6:.1f}M (text {sum(p.numel() for p in model.model.text_model.parameters()) / 1e6:.1f}M, vision {sum(p.numel() for p in model.model.vision_model.parameters()) / 1e6:.1f}M) | tokens/window {len(ids)} (image {len(img_pos)}) | prompt: {PROMPT!r}", flush=True)
    if a.verify:
        with torch.no_grad():
            pv = nat["pixel_values"].to(dev, torch.bfloat16)
            native = model(input_ids=nat["input_ids"].to(dev), attention_mask=nat["attention_mask"].to(dev), pixel_values=pv,
                           pixel_attention_mask=nat["pixel_attention_mask"].to(dev), output_hidden_states=True, use_cache=False)
            nh = native.hidden_states
            # splice route fed with the processor's own pixel values (isolates the splice) ...
            fe_p = _feats(model, pv)
            e = emb(ids)[None].clone(); e[:, img_pos] = fe_p.reshape(1, -1, fe_p.shape[-1])
            o = model.model.text_model(inputs_embeds=e, output_hidden_states=True, use_cache=False).hidden_states
            d_splice = max(float((nh[l][:, -1] - o[l][:, -1]).abs().max()) for l in (16, len(nh) - 1))
            ref = float(max(nh[l][:, -1].abs().max() for l in (16, len(nh) - 1)))
            # ... and with OUR resize (224 -> 512 bicubic) on the same frames, vs the processor's resize
            fe_o = frame_embeds(model, fr0[:W], dev)
            v = window_forward(model, ids, img_pos, emb_table, fe_o, [W - 1], dev)
            d_resize = float((v[0, 0].float().to(dev) - nh[len(nh) - 1][0, -1].float()).abs().max())
        print(f"VERIFY splice-vs-native max|diff| {d_splice:.4f} (hidden magnitude max {ref:.1f}); our-resize-vs-processor-resize last-layer last-pos max|diff| {d_resize:.4f}", flush=True)
    meta_f = out / "feat_meta.json"
    started, wins, frames = time.time(), 0, 0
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
            fr = np.load(c["array"], mmap_mode="r")[: c["frames"]]
            fe = None
            fed = Path(a.frame_emb_dir) / f"{stem}.npy" if a.frame_emb_dir else None
            if fed is not None and fed.exists():
                fe = torch.from_numpy(np.load(fed)).to(dev)
            if fe is None:
                fe = frame_embeds(model, fr, dev)
                if fed is not None:
                    fed.parent.mkdir(parents=True, exist_ok=True); np.save(fed, fe.half().cpu().numpy())
            feat = window_forward(model, ids, img_pos, emb_table, fe, list(range(c["frames"])), dev, pooled=a.pooled).numpy()
            tmp = out / f"{stem}.tmp.npy"; np.save(tmp, feat); tmp.rename(dst)
            (out / f"{stem}.json").write_text(json.dumps({k: v for k, v in c.items() if k != "array"}))
            wins += len(feat); frames += len(feat)
            if j % 25 == 0:
                print(f"  {part} {j}/{len(clips)}  {wins / (time.time() - started):.1f} windows/s", flush=True)
    secs = time.time() - started
    meta_f.write_text(json.dumps(dict(model=a.model, res=512, grid=0, d=960, k_tokens=82 if a.pooled else 4, tower_params_m=round(n_params / 1e6, 1), frames_per_s=round(wins / max(secs, 1e-9), 1),
                                      windows_per_s=round(wins / max(secs, 1e-9), 1), tokens_per_window=int(len(ids)), image_tokens_per_window=int(len(img_pos)),
                                      prompt=PROMPT, mid_layer=MID_LAYER, tokens=("[last pos, text mean, 16 frame means, 64 quadrant means] final layer" if a.pooled else "[last pos L32, mean image L32, last pos L16, mean image L16]"), lora=a.lora, dtype="bfloat16")))
    print(f"done: {wins} windows in {secs / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
