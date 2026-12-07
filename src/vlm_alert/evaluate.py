"""Score a trained alert head exactly like R3, by reusing fcw_student (validate, lead_times, score_test, official) and
kdvn_badas (fa_threshold_table, event_recall) unchanged: only score_windows is swapped for a lookup of our per-frame risks.

  dev (val split, 150 clips): AP@0.5/1.0/1.5 + mAP, AUC, lead@0.7/0.9, event recall + median lead at 0.5 / 1 / 2 false alerts per hour
  --test: the official Nexar test (test-public + test-private) through fcw_student.official + solution.csv. ONLY with a locked
          checkpoint (written by train.py after choosing epoch + score variant on dev); run it once.
  python evaluate.py --ckpt OUT/vlm_head.pt [--test]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import config as C
import data as D
from model import AlertHead


@torch.no_grad()
def run_head(head, clips, device, bs=16):
    """{feature path: (logits3 [F,3], risk logit [F]) as numpy} from a causal pass over each whole clip."""
    head.eval()
    out = {}
    order = sorted(range(len(clips)), key=lambda i: clips[i]["frames"])
    for s in range(0, len(order), bs):
        part = [clips[i] for i in order[s:s + bs]]
        T = max(c["frames"] for c in part)
        x = None
        for j, c in enumerate(part):
            f = np.load(c["array"])
            if x is None:
                x = torch.zeros(len(part), T, *f.shape[1:], dtype=torch.float16)
            x[j, : len(f)] = torch.from_numpy(f[:T])
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            lg, rk = head(x.to(device))
        for j, c in enumerate(part):
            out[c["array"]] = (lg[j, : c["frames"]].float().cpu().numpy(), rk[j, : c["frames"]].float().cpu().numpy())
    return out


def per_frame_scores(raw, variant):
    return {k: D.to_score(lg, rk, variant) for k, (lg, rk) in raw.items()}


def recall_table(per_frame, clips, budgets=(0.5, 1.0, 2.0), stride=2):
    """Event recall + median lead at thresholds chosen so normal driving gets <= budget alerts/hour (rising crossings, kdvn_badas definitions)."""
    import kdvn_badas as K
    S = C.student()
    vclips, sc = [], {}
    for c in clips:
        key = f"{c['id']}_{c['index']}"
        e = list(range(S.FRAMES - 1, c["frames"], stride))
        sc[key] = ([c["times"][i] for i in e], [float(per_frame[c["array"]][i]) for i in e])
        vclips.append(dict(id=key, cls="crash" if c["label"] == 1 else "normal"))
    thr, hours = K.fa_threshold_table(sc, vclips, budgets, stride)
    return dict(normal_hours=hours, threshold={str(b): t for b, t in thr.items()},
                crash_recall={str(b): K.event_recall(sc, vclips, ("crash",), t) for b, t in thr.items()})


def calibrate_bias(raw, clips, label_cfg=None, grid=np.arange(-2.0, 4.01, 0.25)):
    """Per-class logit offsets (OBSERVE, ALERT; SILENT fixed at 0) chosen ON DEV to maximise 3-class macro-F1: a dev-tuned calibration, so the
    calibrated 3-class numbers are optimistic (same dev used to tune and to report). Returns (bias [3], three_class dict with the bias applied)."""
    best = (-1.0, None)
    for bo in grid:
        for ba in grid:
            b = np.array([0.0, bo, ba])
            r = three_class({k: (lg + b, rk) for k, (lg, rk) in raw.items()}, clips, label_cfg)
            if r["macro_f1"] > best[0]:
                best = (r["macro_f1"], b)
    b = best[1]
    out = three_class({k: (lg + b, rk) for k, (lg, rk) in raw.items()}, clips, label_cfg)
    out["bias_observe_alert"] = [float(b[1]), float(b[2])]
    return b, out


def three_class(raw, clips, label_cfg=None):
    """3-class per-tick metrics on supervised dev frames (argmax of the 3 logits): per-class precision/recall/F1, macro-F1, balanced accuracy."""
    cfg = label_cfg or {}
    y = np.concatenate([D.frame_labels(c, cfg.get("alert_window"), cfg.get("safe")) for c in clips])
    p = np.concatenate([raw[c["array"]][0].argmax(-1) for c in clips])
    keep = y >= 0
    y, p = y[keep], p[keep]
    out, f1s, recs = {}, [], []
    for k, name in enumerate(C.CLASSES):
        tp, fp, fn = int(((p == k) & (y == k)).sum()), int(((p == k) & (y != k)).sum()), int(((p != k) & (y == k)).sum())
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        out[name] = dict(n=int((y == k).sum()), precision=round(pr, 4), recall=round(rc, 4), f1=round(f1, 4))
        if (y == k).any():
            f1s.append(f1); recs.append(rc)
    out["macro_f1"], out["balanced_acc"] = round(float(np.mean(f1s)), 4), round(float(np.mean(recs)), 4)
    return out


@torch.no_grad()
def causal_check(head, clips, device, variant, n_clips=6, ticks=4):
    """The tick-by-tick claim: the head at tick e sees frames <= e only. Re-run the head on the PREFIX features[:e+1] for a few
    clips/ticks and compare with the score read from the full-clip pass. Returns the largest absolute difference (should be ~0)."""
    head.eval()
    worst = 0.0
    for c in clips[:: max(1, len(clips) // n_clips)][:n_clips]:
        f = torch.from_numpy(np.load(c["array"]))[None]
        lg, rk = head(f.to(device))
        full = D.to_score(lg[0].float().cpu().numpy(), rk[0].float().cpu().numpy(), variant)
        for e in np.linspace(15, c["frames"] - 1, ticks).astype(int):
            lg2, rk2 = head(f[:, : e + 1].to(device))
            pre = D.to_score(lg2[0, -1].float().cpu().numpy(), rk2[0, -1].float().cpu().numpy(), variant)
            worst = max(worst, abs(float(pre) - float(full[e])))
    return worst


def dev_metrics(head, clips, device, variant, raw=None, with_recall=True, label_cfg=None):
    raw = raw or run_head(head, clips, device)
    pf = per_frame_scores(raw, variant)
    with D.scoring_as_student(pf) as S:
        m = S.validate(None, clips, device)
    if with_recall:
        m["recall_at_fa_per_h"] = recall_table(pf, clips)
        m["three_class"] = three_class(raw, clips, label_cfg)
        m["causal_check_max_abs_diff"] = causal_check(head, clips, device, variant)
        m["three_class_dev_calibrated"] = calibrate_bias(raw, clips, label_cfg)[1]
    return m


def official_test(head, clips_by_part, device, variant, solution):
    clips = [c for p in C.PARTS_TEST for c in clips_by_part[p]]
    pf = per_frame_scores(run_head(head, clips, device), variant)
    with D.scoring_as_student(pf) as S:
        scores = S.score_test(None, clips, device)
        return S.official(scores, solution)


def load_ckpt(path, device):
    ck = torch.load(path, map_location="cpu")
    head = AlertHead(**ck["cfg"]).to(device)
    head.load_state_dict(ck["state"])
    return head, ck


def footprint(head, meta):
    """params and cost of one decision tick when streaming (one new frame through the tower per tick at 8 fps; the head re-runs on the cached window)."""
    tower_p = (meta.get("tower_params_m") or 0) * 1e6
    n_tok = (meta["res"] // 16) ** 2  # SigLIP patch 16 tokens/frame (UNVERIFIED for patch-14 towers; ms measured by extract.py is the reference)
    return dict(head_params_m=round(head.n_params() / 1e6, 2), tower_params_m=meta.get("tower_params_m"),
                tower_gflops_per_frame_est=round(2 * tower_p * n_tok / 1e9, 1), tower_frames_per_s_measured_on_extract=meta.get("frames_per_s"),
                note="R3 reference: ViT-S 22M, 16 frames per window; see docs/vlm_alert_plan_2026-12-02.md section g")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--feat-dir", default=C.FEAT_DIR)
    ap.add_argument("--solution", default=C.SOLUTION)
    ap.add_argument("--test", action="store_true", help="official Nexar test; needs a locked checkpoint")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, ck = load_ckpt(a.ckpt, dev)
    if not ck.get("locked"):
        raise SystemExit("checkpoint is not locked (selected on dev by train.py): refusing to score")
    variant, meta = ck["variant"], D.feat_meta(a.feat_dir)
    res = dict(ckpt=str(a.ckpt), variant=variant, epoch=ck["epoch"], footprint=footprint(head, meta), feature_meta=meta)
    dev_clips = D.load_feats(a.feat_dir, C.PARTS_DEV)
    t0 = time.time()
    res["dev"] = dev_metrics(head, dev_clips, dev, variant, label_cfg=ck.get("label_cfg"))
    res["label_cfg"] = ck.get("label_cfg")
    res["dev_clips"] = dict(crash=sum(c["label"] == 1 for c in dev_clips), normal=sum(c["label"] == 0 for c in dev_clips))
    if a.test:
        by = {p: D.load_feats(a.feat_dir, (p,)) for p in C.PARTS_TEST}
        res["official_test"] = official_test(head, by, dev, variant, a.solution)
    res["seconds"] = round(time.time() - t0, 1)
    out = Path(a.out or Path(a.ckpt).with_suffix(".eval.json"))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("feature_meta",)}, indent=1))


if __name__ == "__main__":
    main()
