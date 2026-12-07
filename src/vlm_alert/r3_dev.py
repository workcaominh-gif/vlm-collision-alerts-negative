"""R3 (AplusVN_probe, ViT-S) on the SAME dev split (val) with the SAME scoring code as the VLM head: per-frame R3 risks for every window end
(fcw_student.score_windows on the clips224 frames), then fcw_student.validate / lead_times through data.scoring_as_student and
evaluate.recall_table (kdvn_badas fa_threshold_table / event_recall). Needs timm + modeling_finetune.py (VideoMAEv2) in --code-dir.
  python r3_dev.py --ckpt eval/fcw/ckpt_local/AplusVN_probe_r3h.pt --code-dir ./work/code --clips224 ./work/clips224 --out r3_dev.json
"""
import argparse, json, sys, time
import numpy as np, torch
import config as C
import data as D
from evaluate import recall_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--code-dir", default="./work/code")
    ap.add_argument("--clips224", default=C.CLIPS224)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.code_dir)
    import kdvn_badas as K
    S = C.student()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = K.make_model(None, dev, code_dir=a.code_dir)
    print("load_state_dict:", m.load_state_dict(torch.load(a.ckpt, map_location="cpu"), strict=False), flush=True)
    m.net.with_cp = False
    m.eval()
    clips = S.load_cache(a.clips224, "val")
    t0 = time.time()
    pf = {}
    for c in clips:
        items = [(c, e) for e in range(S.FRAMES - 1, c["frames"])]
        r = np.zeros(c["frames"])
        r[S.FRAMES - 1:] = S.score_windows(m, items, dev)
        pf[c["array"]] = r
    sec = time.time() - t0
    nwin = sum(c["frames"] - S.FRAMES + 1 for c in clips)
    with D.scoring_as_student(pf) as S2:
        res = S2.validate(None, clips, dev)
    res["recall_at_fa_per_h"] = recall_table(pf, clips)
    res["dev_clips"] = dict(crash=sum(c["label"] == 1 for c in clips), normal=sum(c["label"] == 0 for c in clips))
    # cost: R3 re-runs the whole 16-frame window per tick
    x = torch.randint(0, 255, (8, 16, 224, 224, 3), dtype=torch.uint8, device=dev)
    xs = S.prep(x)
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
        m(xs[:1]); torch.cuda.synchronize() if dev.type == "cuda" else None
        t1 = time.time()
        for _ in range(5): m(xs)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        wps = 5 * 8 / (time.time() - t1)
    res["footprint"] = dict(params_m=round(sum(p.numel() for p in m.parameters()) / 1e6, 2), backbone_params_m=round(sum(p.numel() for p in m.net.parameters()) / 1e6, 2),
                            windows_per_s_batch8=round(wps, 1), windows_scored=nwin, scoring_seconds=round(sec, 1))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
