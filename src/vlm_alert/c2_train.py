"""Arm C2: light fine-tuning of the language-model BODY of SmolVLM2-500M (own minimal LoRA r=16 on the attention + MLP projections of SmolLM2, lora.py), VLAlert-style but with our
classification objective. Tower + connector frozen (their per-frame outputs are cached by `extract_llm.py --pooled --frame-emb-dir`, so windows are built online
from cached frame embeddings and only the LM runs, with gradient checkpointing, bf16). Readout = a learned query attending over ALL final-layer token states of the
window (1299 tokens) -> 3 classes + risk logit, per tick (a WINDOW-level model). Same labels, class-weighted CE (+ label smoothing) + risk BCE as train.py. Epoch + score variant picked on dev
(val mAP through fcw_student.validate, like every other arm); the best LoRA + readout is saved. The official test is never touched.
UNVERIFIED (ours): rank 16, alpha 32, lr 2e-4 (LoRA) / 1e-3 (readout), 6 sampled ticks per clip per epoch, batch 8, <= 4 epochs, patience 2.
After training: `extract_llm.py --pooled --lora OUT/c2.pt` re-extracts pooled states with the adapted LM and train.py fits the same temporal head on them.
"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
import data as D
import extract_llm as X
import lora as L
from train import class_weights


class Readout(nn.Module):
    def __init__(self, d=960, heads=8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.cls, self.risk = nn.Linear(d, 3), nn.Linear(d, 1)

    def forward(self, h):  # h [B, L, d] final-layer states
        z, _ = self.attn(self.q.expand(len(h), -1, -1), h, h)
        z = self.ln(z[:, 0])
        return self.cls(z), self.risk(z).squeeze(-1)


def window_inputs(fe_list, ends, ids, img_pos, emb, dev):
    """fe_list: per-sample [F,64,960] cpu fp16 arrays; ends: tick indices -> inputs_embeds [B, L, 960] bf16"""
    B = len(ends)
    idx = [[max(0, e - X.W + 1 + j) for j in range(X.W)] for e in ends]
    fr = torch.stack([torch.from_numpy(np.ascontiguousarray(fe[i])) for fe, i in zip(fe_list, idx)]).to(dev)  # B,16,64,960
    e = emb(ids).unsqueeze(0).repeat(B, 1, 1)
    e[:, img_pos] = fr.reshape(B, -1, fr.shape[-1]).to(e.dtype)
    return e


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.PRIMARY)
    ap.add_argument("--clips224", default=C.CLIPS224)
    ap.add_argument("--frame-emb-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="c2")
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--per-clip", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--ls", type=float, default=0.1)
    ap.add_argument("--cw-power", type=float, default=0.5)
    ap.add_argument("--max-minutes", type=float, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dev = torch.device("cuda"); S = C.student(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
    proc = AutoProcessor.from_pretrained(a.model)
    tm = model.model.text_model
    lps, nlin = L.apply_lora(tm, a.rank, 2 * a.rank)
    for p in model.parameters():
        if not any(p is q for q in lps): p.requires_grad = False
    tm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    emb = tm.get_input_embeddings()
    tr, va = S.load_cache(a.clips224, "train"), S.load_cache(a.clips224, "val")
    if a.limit: tr, va = tr[: a.limit], va[: a.limit]
    _, nat = X.build_template(proc, np.load(va[0]["array"]))
    ids = nat["input_ids"][0].to(dev); img_pos = (ids == model.config.image_token_id).nonzero().squeeze(-1)
    del nat
    ro = Readout().to(dev)
    n_lora = sum(p.numel() for p in lps)
    print(f"C2: LoRA on {nlin} linears, trainable LoRA {n_lora / 1e6:.2f}M + readout {sum(p.numel() for p in ro.parameters()) / 1e6:.2f}M | tokens/window {len(ids)} | train {len(tr)} dev {len(va)}", flush=True)
    lab = [D.frame_labels(c, None) for c in tr]; rsk = [D.risk_target(y) for y in lab]
    cw, counts = class_weights(lab, a.cw_power)
    opt = torch.optim.AdamW([dict(params=lps, lr=a.lr_lora, weight_decay=0.0), dict(params=ro.parameters(), lr=a.lr_head, weight_decay=0.01)])
    base = [a.lr_lora, a.lr_head]
    steps = a.epochs * math.ceil(len(tr) * a.per_clip / a.batch); step = 0
    fe_path = lambda c: Path(a.frame_emb_dir) / f"{Path(c['array']).stem}.npy"   # noqa: E731
    best = dict(score=-1.0); log = []; t_start = time.time()

    @torch.no_grad()
    def dev_scores():
        tm.eval(); ro.eval(); pf = {v: {} for v in C.SCORES}
        for c in va:
            fe = np.load(fe_path(c), mmap_mode="r"); ends = list(range(S.FRAMES - 1, c["frames"]))
            raws = [np.zeros((c["frames"], 3)), np.zeros(c["frames"])]
            lg_all, rk_all = [], []
            for s in range(0, len(ends), 16):
                part = ends[s:s + 16]
                h = tm(inputs_embeds=window_inputs([fe] * len(part), part, ids, img_pos, emb, dev), use_cache=False).last_hidden_state
                lg, rk = ro(h.float()); lg_all.append(lg.float().cpu().numpy()); rk_all.append(rk.float().cpu().numpy())
            raws[0][S.FRAMES - 1:], raws[1][S.FRAMES - 1:] = np.concatenate(lg_all), np.concatenate(rk_all)
            for v in C.SCORES:
                pf[v][c["array"]] = D.to_score(raws[0], raws[1], v)
        res = {}
        for v in C.SCORES:
            with D.scoring_as_student(pf[v]) as S2:
                res[v] = S2.validate(None, va, dev)["mAP_nexar"]
        return res

    for ep in range(1, a.epochs + 1):
        tm.train(); ro.train(); t0 = time.time()
        samples = []
        for i, y in enumerate(lab):
            ok = np.nonzero(y >= 0)[0]
            samples += [(i, int(e)) for e in rng.sample(list(ok), min(a.per_clip, len(ok)))]
        rng.shuffle(samples); run_l = 0.0; n = 0
        for b in range(0, len(samples), a.batch):
            part = samples[b:b + a.batch]
            fes = [np.load(fe_path(tr[i]), mmap_mode="r") for i, _ in part]
            e = window_inputs(fes, [t for _, t in part], ids, img_pos, emb, dev)
            y = torch.tensor([lab[i][t] for i, t in part], device=dev); r = torch.tensor([rsk[i][t] for i, t in part], device=dev)
            for g, lr0 in zip(opt.param_groups, base):
                g["lr"] = lr0 * min(1.0, (step + 1) / 30) * 0.5 * (1 + math.cos(math.pi * step / steps))
            h = tm(inputs_embeds=e, use_cache=False).last_hidden_state
            lg, rk = ro(h.float())
            loss = F.cross_entropy(lg, y, weight=cw.to(dev), label_smoothing=a.ls)
            m = r >= 0
            if m.any(): loss = loss + F.binary_cross_entropy_with_logits(rk[m], r[m].float())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(lps) + list(ro.parameters()), 1.0); opt.step(); step += 1
            run_l += float(loss); n += 1
            if n % 200 == 0: print(f"  ep{ep} step {n}/{math.ceil(len(samples) / a.batch)} loss {run_l / n:.3f} {(time.time() - t0) / n:.2f}s/step", flush=True)
        sc = dev_scores()
        row = dict(epoch=ep, loss=round(run_l / max(n, 1), 4), minutes=round((time.time() - t0) / 60, 1), **{k: round(v, 4) for k, v in sc.items()})
        for v, s in sc.items():
            if s > best["score"]:
                best = dict(score=s, epoch=ep, variant=v)
                torch.save(dict(lora=L.lora_state(tm), readout=ro.state_dict(), variant=v, epoch=ep, args=vars(a), rank=a.rank), out / f"{a.name}.pt")
        log.append(row); print(json.dumps(row), "| best", best, flush=True)
        if a.patience and ep - best["epoch"] >= a.patience: print("early stop", flush=True); break
        if (time.time() - t_start) / 60 > a.max_minutes: print("time budget reached", flush=True); break
    (out / f"{a.name}.json").write_text(json.dumps(dict(best=best, log=log, args=vars(a), lora_params_m=round(n_lora / 1e6, 2), n_linears=nlin, tokens_per_window=int(len(ids)), prompt=X.PROMPT), indent=1))
    print("LOCKED", best, flush=True)


if __name__ == "__main__":
    main()
