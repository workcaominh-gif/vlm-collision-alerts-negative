"""Train the causal alert head on cached frozen-tower features (minutes on one GPU, seconds on CPU for the smoke test).
Per frame, 3 classes (SILENT / OBSERVE / ALERT; data.frame_labels) with class-weighted CE + a binary risk head (the R3 target, BCE)
+ optional pairwise ranking (--rank-w). After every epoch the dev split (val) picks epoch AND score variant; the best is saved
LOCKED to {out}/{name}.pt. The official test is never touched here.
  python train.py --feat-dir ./work/ramp/vlm_feat --out ./work/ramp/vlm_out --name vlm_smol500
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import config as C
import data as D
import evaluate as E
from model import AlertHead


def make_batches(clips, labels, risks, bs, shuffle, rng):
    idx = list(range(len(clips)))
    if shuffle:
        rng.shuffle(idx)
    for s in range(0, len(idx), bs):
        part = [idx[i] for i in range(s, min(s + bs, len(idx)))]
        T = max(clips[i]["frames"] for i in part)
        x = y = r = None
        for j, i in enumerate(part):
            f = np.load(clips[i]["array"])
            if x is None:
                x = torch.zeros(len(part), T, *f.shape[1:], dtype=torch.float16)
                y = torch.full((len(part), T), C.IGNORE, dtype=torch.long)
                r = torch.full((len(part), T), -1, dtype=torch.long)
            x[j, : len(f)] = torch.from_numpy(f)
            y[j, : len(f)] = torch.from_numpy(labels[i])
            r[j, : len(f)] = torch.from_numpy(risks[i])
        yield x, y, r


def class_weights(labels, power):
    n = np.bincount(np.concatenate(labels)[np.concatenate(labels) >= 0], minlength=3).astype(float)
    w = (n.sum() / (3 * np.maximum(n, 1))) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32), n


def rank_loss(risk, r, k=64):
    pos, neg = risk[r == 1], risk[r == 0]
    if len(pos) == 0 or len(neg) == 0:
        return risk.sum() * 0
    pos = pos[torch.randperm(len(pos), device=risk.device)[:k]]
    neg = neg.topk(min(k, len(neg))).values  # hardest normal frames
    return F.softplus(neg[None, :] - pos[:, None]).mean()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default=C.FEAT_DIR)
    ap.add_argument("--out", default=C.OUT_DIR)
    ap.add_argument("--name", default="vlm_head")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--in-drop", type=float, default=0.1)
    ap.add_argument("--cw-power", type=float, default=0.5, help="class weight = (n/(3 n_c))^power; 0 = unweighted")
    ap.add_argument("--risk-w", type=float, default=1.0)
    ap.add_argument("--rank-w", type=float, default=0.0)
    ap.add_argument("--alert-window", type=float, default=None, help="seconds; default 1.5 (R3). 5 = VLAlert's window")
    ap.add_argument("--safe", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ls", type=float, default=0.0, help="label smoothing of the 3-class CE")
    ap.add_argument("--patience", type=int, default=0, help="stop when dev mAP has not improved for this many epochs (0 = never)")
    ap.add_argument("--token-sel", default="all", help="which cached tokens the head sees: all | mean | grid | a:b (token index slice)")
    a = ap.parse_args(argv)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = D.feat_meta(a.feat_dir)
    tr, va = D.load_feats(a.feat_dir, C.PARTS_TRAIN), D.load_feats(a.feat_dir, C.PARTS_DEV)
    if not tr or not va:
        raise SystemExit(f"no features: train {len(tr)} dev {len(va)} in {a.feat_dir}")
    lab = [D.frame_labels(c, a.alert_window, a.safe) for c in tr]
    rsk = [D.risk_target(y) for y in lab]
    cw, counts = class_weights(lab, a.cw_power)
    print(f"train clips {len(tr)} (crash {sum(c['label'] == 1 for c in tr)}) dev clips {len(va)} | frames SILENT/OBSERVE/ALERT {counts.astype(int).tolist()} "
          f"| class weights {cw.tolist()} | tower {meta['model']} D={meta['d']} K={meta['k_tokens']}", flush=True)
    head = AlertHead(meta["d"], meta["k_tokens"], d=a.d, layers=a.layers, heads=a.heads, drop=a.drop, in_drop=a.in_drop, token_sel=a.token_sel).to(dev)
    print(f"head params {head.n_params() / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * math.ceil(len(tr) / a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // a.epochs)) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    best = dict(score=-1.0)
    log = []
    for ep in range(1, a.epochs + 1):
        head.train(); t0 = time.time(); run = 0.0; n = 0
        for x, y, r in make_batches(tr, lab, rsk, a.batch, True, rng):
            x, y, r = x.to(dev), y.to(dev), r.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                lg, rk = head(x)
            lg, rk = lg.float(), rk.float()
            loss = F.cross_entropy(lg.reshape(-1, 3), y.reshape(-1), weight=cw.to(dev), ignore_index=C.IGNORE, label_smoothing=a.ls)
            m = r >= 0
            if a.risk_w and m.any():
                loss = loss + a.risk_w * F.binary_cross_entropy_with_logits(rk[m], r[m].float())
            if a.rank_w:
                loss = loss + a.rank_w * rank_loss(rk, r)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step(); sched.step()
            run += float(loss); n += 1
        raw = E.run_head(head, va, dev)
        row = dict(epoch=ep, loss=run / max(n, 1), secs=round(time.time() - t0, 1))
        for v in C.SCORES:
            mm = E.dev_metrics(head, va, dev, v, raw=raw, with_recall=False)
            row[v] = round(mm["mAP_nexar"], 4)
            if mm["mAP_nexar"] > best["score"]:
                best = dict(score=mm["mAP_nexar"], epoch=ep, variant=v)
                torch.save(dict(cfg=head.cfg, state=head.state_dict(), variant=v, epoch=ep, locked=True, dev_mAP=mm["mAP_nexar"],
                                label_cfg=dict(alert_window=a.alert_window, safe=a.safe), feat_meta=meta, args=vars(a)), out / f"{a.name}.pt")
        log.append(row)
        print(json.dumps(row), "| best", best, flush=True)
        if a.patience and ep - best["epoch"] >= a.patience:
            print(f"early stop at epoch {ep}", flush=True)
            break
    (out / f"{a.name}.json").write_text(json.dumps(dict(best=best, log=log, args=vars(a)), indent=1))
    print("LOCKED", best, "->", out / f"{a.name}.pt", flush=True)


if __name__ == "__main__":
    main()
