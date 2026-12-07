"""Arm R training: LoRA on SmolLM2 + fuse/resampler/projector; trunk frozen (hash-checked). Text CE only. Dev (VN val) teacher-forced CE selects the epoch; checkpoint written LOCKED.
  python r_train.py --samples samples_train.jsonl --dev samples_val.jsonl --trunk-ckpt .../student_vits_kd_vn.pt --out OUT --name armR [--no-heat]
  (smoke hook: --model-obj <module with build(a, dev)> uses a stub model)"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import common as K
import r_model as M


def batch_x(rows, idx, dev):
    xs = [K.window(idx[r["clip"]], K.end_frame(idx[r["clip"]], r)) for r in rows]
    return torch.from_numpy(K.prep_np(np.stack(xs))).to(dev)


@torch.no_grad()
def dev_ce(model, rows, idx, dev, bs=8, limit=400):
    model.eval(); tot, n = 0.0, 0
    for b in range(0, min(len(rows), limit), bs):
        part = rows[b:b + bs]; t, m = M.pad_targets(model, [r["text"] for r in part], dev)
        tot += float(model.text_loss(batch_x(part, idx, dev), t, m)) * len(part); n += len(part)
    return tot / max(n, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--dev", required=True); ap.add_argument("--cache", default=K.P["vn_cache"]); ap.add_argument("--out", default=K.P["out"]); ap.add_argument("--name", default="armR")
    ap.add_argument("--trunk-ckpt"); ap.add_argument("--lm", default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct"); ap.add_argument("--n-tokens", type=int, default=64); ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--no-heat", action="store_true", help="ablation: no heat channel / heat-weighted pooling / peak coordinates")
    ap.add_argument("--lr-head", type=float, default=1e-3); ap.add_argument("--lr-lora", type=float, default=2e-4)   # same defaults as arm D (U for this task)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--patience", type=int, default=2); ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--model-obj", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = M.build_real(a, dev) if a.model_obj is None else __import__(a.model_obj, fromlist=["build"]).build(a, dev)
    idx = K.cache_index(a.cache); tr = [r for r in K.read_jsonl(a.samples) if r["clip"] in idx]; va = [r for r in K.read_jsonl(a.dev) if r["clip"] in idx]
    assert all(r["split"] == "train" for r in tr) and all(r["split"] == "val" for r in va), "train file must be split=train, dev file split=val (never test)"
    assert not ({r["source_video"] for r in tr} & {r["source_video"] for r in va}), "source video shared between train and dev"
    hp, lp = model.trainable(); groups = [dict(params=hp, lr=a.lr_head, weight_decay=0.01)] + ([dict(params=lp, lr=a.lr_lora, weight_decay=0.0)] if lp else [])
    for g in groups:
        for p in g["params"]: p.requires_grad = True
    opt = torch.optim.AdamW(groups); base = [g["lr"] for g in groups]; steps = a.epochs * math.ceil(len(tr) / a.batch); step = 0
    print(f"arm R: train rows {len(tr)} dev rows {len(va)} | trainable head {sum(p.numel() for p in hp) / 1e6:.2f}M LoRA {sum(p.numel() for p in lp) / 1e6:.2f}M | heat {'off' if a.no_heat else 'on'}", flush=True)
    best, log, t0 = dict(ce=1e9), [], time.time(); done = False
    for ep in range(1, a.epochs + 1):
        model.train(); random.shuffle(tr); run, n = 0.0, 0
        for b in range(0, len(tr), a.batch):
            part = tr[b:b + a.batch]; t, m = M.pad_targets(model, [r["text"] for r in part], dev)
            for g, lr0 in zip(opt.param_groups, base): g["lr"] = lr0 * min(1.0, (step + 1) / 30) * 0.5 * (1 + math.cos(math.pi * step / max(steps, 1)))
            loss = model.text_loss(batch_x(part, idx, dev), t, m)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0); opt.step()
            step += 1; run += float(loss); n += 1
            if a.max_steps and step >= a.max_steps: done = True; break
            if (time.time() - t0) / 60 > a.max_minutes: print("time budget reached", flush=True); done = True; break
        ok, h = model.check_trunk(); assert ok, "trunk changed"
        ce = dev_ce(model, va, idx, dev); row = dict(epoch=ep, train_ce=round(run / max(n, 1), 4), dev_ce=round(ce, 4), minutes=round((time.time() - t0) / 60, 2)); log.append(row); print(json.dumps(row), flush=True)
        if ce < best["ce"]:
            best = dict(ce=ce, epoch=ep)
            state = {k: v for k, v in model.state_dict().items() if k.startswith(("fuse.", "pool.", "proj.")) or k.split(".")[-1] in ("A", "B")}
            torch.save(dict(state=state, args=vars(a), cfg=model.cfg, locked=True, trunk_hash=h, trunk_ckpt=a.trunk_ckpt, epoch=ep, dev_ce=ce), out / f"{a.name}.pt")
        if done or ep - best["epoch"] >= a.patience: break
    (out / f"{a.name}.json").write_text(json.dumps(dict(best=best, log=log, args=vars(a)), indent=1)); print("LOCKED", best, flush=True)


if __name__ == "__main__":
    main()
