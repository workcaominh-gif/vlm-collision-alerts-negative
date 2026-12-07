"""Stage 2: end-to-end fine-tuning of the LAST N BLOCKS of the VLM vision tower (+ post-LayerNorm) together with the temporal head, on the
clips224 frames. Choice: unfreeze last N=4 of 12 SigLIP blocks instead of LoRA - no extra dependency, no new modules to explain, autograd builds no
graph for the frozen first blocks (so it is cheap), and it is the same idea as R3's layer-wise lr decay (top layers move most). Tower weights are
kept in fp32 (master) with bf16 autocast. Selection = dev (val) mAP, like train.py; the checkpoint is written LOCKED; the official test is never touched.
  python finetune.py --clips224 ./work/clips224 --out OUT --name s2 --init-head OUT_STAGE1/best.pt
UNVERIFIED (our defaults, not sourced): N=4, tower lr 2e-5, head lr 1e-4, 8 epochs, segment 32 frames, batch 8 clips, flip + R3's photometric jitter.
"""
import argparse, json, math, random, shutil, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import config as C
import data as D
import evaluate as E
import extract as X
from model import AlertHead
from train import class_weights


def trainable_tower(tower, n_blocks):
    for p in tower.parameters():
        p.requires_grad = False
    mods = list(tower.encoder.layers[len(tower.encoder.layers) - n_blocks:]) + [tower.post_layernorm]
    ps = [p for m in mods for p in m.parameters()]
    for p in ps:
        p.requires_grad = True
    return ps


def segment(c, arr, labels, risks, L, rng):
    F_ = c["frames"]
    s = rng.randint(0, max(F_ - L, 0))
    e = min(F_, s + L)
    y = np.full(L, C.IGNORE); r = np.full(L, -1)
    y[: e - s], r[: e - s] = labels[s:e], risks[s:e]
    y[:15], r[:15] = C.IGNORE, -1  # positions without a full 16-frame context inside the segment are never supervised
    return arr[s:e], y, r


def encode_split(tower_run, clips, out_dir, mean, std, grid, dev):
    """features of the CURRENT tower for `clips` (bf16 autocast) into out_dir (same layout as extract.py) -> clips for load_feats."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    m = torch.tensor(mean, device=dev).view(1, 3, 1, 1); s = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    res = []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for c in clips:
            fr = np.load(c["array"], mmap_mode="r")[: c["frames"]]
            outs = []
            for i in range(0, len(fr), 96):
                x = torch.from_numpy(np.ascontiguousarray(fr[i:i + 96])).to(dev).permute(0, 3, 1, 2).float() / 255
                outs.append(X.pool_tokens(tower_run(((x - m) / s)).float(), grid).half().cpu())
            feat = torch.cat(outs).numpy()
            stem = Path(c["array"]).stem
            np.save(out_dir / f"{stem}.npy", feat)
            meta = {k: v for k, v in c.items() if k != "array"}
            (out_dir / f"{stem}.json").write_text(json.dumps(meta))
            res.append(dict(meta, array=str(out_dir / f"{stem}.npy")))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.PRIMARY)
    ap.add_argument("--clips224", default=C.CLIPS224)
    ap.add_argument("--out", default=C.OUT_DIR)
    ap.add_argument("--name", default="s2")
    ap.add_argument("--init-head", default=None, help="stage-1 head checkpoint to warm-start from (same cfg)")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seg", type=int, default=32)
    ap.add_argument("--lr-tower", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--alert-window", type=float, default=None)
    ap.add_argument("--cw-power", type=float, default=0.5)
    ap.add_argument("--ls", type=float, default=0.1)
    ap.add_argument("--risk-w", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N train / dev clips")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = C.student()
    run, mean, std, n_params = X.load_tower(a.model, dev, torch.float32)   # fp32 master weights, bf16 autocast below
    tower = run.tower
    tr = S.load_cache(a.clips224, "train"); va = S.load_cache(a.clips224, "val")
    if a.limit:
        tr, va = tr[: a.limit], va[: a.limit]
    lab = [D.frame_labels(c, a.alert_window) for c in tr]; rsk = [D.risk_target(y) for y in lab]
    cw, counts = class_weights(lab, a.cw_power)
    if a.init_head:
        ck = torch.load(a.init_head, map_location="cpu"); head = AlertHead(**ck["cfg"]); head.load_state_dict(ck["state"])
    else:
        with torch.no_grad():
            d_in = run(torch.zeros(1, 3, 224, 224, device=dev)).shape[-1]
        head = AlertHead(d_in, 1 + a.grid ** 2)
    head = head.to(dev)
    tps = trainable_tower(tower, a.blocks)
    n_tr = sum(p.numel() for p in tps)
    print(f"stage 2: train clips {len(tr)} dev {len(va)} | tower {n_params / 1e6:.1f}M, trainable {n_tr / 1e6:.1f}M (last {a.blocks} blocks + post-LN) | head {head.n_params() / 1e6:.2f}M | tower lr {a.lr_tower} head lr {a.lr_head}", flush=True)
    opt = torch.optim.AdamW([dict(params=tps, lr=a.lr_tower), dict(params=head.parameters(), lr=a.lr_head)], weight_decay=a.wd)
    base = [a.lr_tower, a.lr_head]
    steps = a.epochs * math.ceil(len(tr) / a.batch); step = 0
    m_ = torch.tensor(mean, device=dev).view(1, 1, 3, 1, 1); s_ = torch.tensor(std, device=dev).view(1, 1, 3, 1, 1)
    best = dict(score=-1.0); log = []
    tmp = out / f"{a.name}_devfeat"
    for ep in range(1, a.epochs + 1):
        tower.train(False); head.train(); t0 = time.time(); order = list(range(len(tr))); rng.shuffle(order); run_l = 0.0; n = 0
        for b in range(0, len(order), a.batch):
            idx = order[b:b + a.batch]
            xs, ys, rs = [], [], []
            for i in idx:
                arr = np.load(tr[i]["array"], mmap_mode="r")  # opened per sample (a cache of 1575 memmaps exhausts file handles)
                x, y, r = segment(tr[i], arr, lab[i], rsk[i], a.seg, rng)
                if len(x) < a.seg:
                    x = np.concatenate([x, np.zeros((a.seg - len(x),) + x.shape[1:], x.dtype)])
                xs.append(torch.from_numpy(np.ascontiguousarray(x))); ys.append(torch.from_numpy(y)); rs.append(torch.from_numpy(r))
            x = torch.stack(xs).to(dev).float() / 255                      # B,T,224,224,3
            flip = torch.rand(x.shape[0], device=dev) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1, 1), torch.flip(x, dims=[3]), x)
            x = S.photometric(x)
            B, T = x.shape[:2]
            x = ((x.permute(0, 1, 4, 2, 3) - m_) / s_).reshape(B * T, 3, 224, 224)
            y, r = torch.stack(ys).to(dev), torch.stack(rs).to(dev)
            for g, lr0 in zip(opt.param_groups, base):
                g["lr"] = lr0 * min(1.0, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / steps))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                tok = run(x)
                feat = X.pool_tokens(tok.float(), a.grid).reshape(B, T, 1 + a.grid ** 2, -1)
                lg, rk = head(feat)
            lg, rk = lg.float(), rk.float()
            loss = F.cross_entropy(lg.reshape(-1, 3), y.reshape(-1), weight=cw.to(dev), ignore_index=C.IGNORE, label_smoothing=a.ls)
            mk = r >= 0
            if a.risk_w and mk.any():
                loss = loss + a.risk_w * F.binary_cross_entropy_with_logits(rk[mk], r[mk].float())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(tps) + list(head.parameters()), 5.0); opt.step(); step += 1
            run_l += float(loss); n += 1
        tower.eval(); head.eval()
        dclips = encode_split(run, va, tmp, mean, std, a.grid, dev)
        raw = E.run_head(head, dclips, dev)
        row = dict(epoch=ep, loss=round(run_l / max(n, 1), 4), minutes=round((time.time() - t0) / 60, 1))
        for v in C.SCORES:
            mm = E.dev_metrics(head, dclips, dev, v, raw=raw, with_recall=False)
            row[v] = round(mm["mAP_nexar"], 4)
            if mm["mAP_nexar"] > best["score"]:
                best = dict(score=mm["mAP_nexar"], epoch=ep, variant=v)
                torch.save(dict(cfg=head.cfg, state=head.state_dict(), variant=v, epoch=ep, locked=True, dev_mAP=mm["mAP_nexar"],
                                label_cfg=dict(alert_window=a.alert_window, safe=None), args=vars(a), stage=2), out / f"{a.name}.pt")
                torch.save({k: v_.cpu() for k, v_ in tower.state_dict().items() if any(k.startswith(f"encoder.layers.{i}.") for i in range(len(tower.encoder.layers) - a.blocks, len(tower.encoder.layers))) or k.startswith("post_layernorm")}, out / f"{a.name}_tower_ft.pt")
        log.append(row); print(json.dumps(row), "| best", best, flush=True)
        if a.patience and ep - best["epoch"] >= a.patience:
            print(f"early stop at epoch {ep}", flush=True); break
    shutil.rmtree(tmp, ignore_errors=True)
    (out / f"{a.name}.json").write_text(json.dumps(dict(best=best, log=log, args=vars(a), tower_params_m=round(n_params / 1e6, 1), trainable_tower_params=n_tr, trainable_tower_params_m=round(n_tr / 1e6, 1)), indent=1))
    print("LOCKED", best, flush=True)


if __name__ == "__main__":
    main()
