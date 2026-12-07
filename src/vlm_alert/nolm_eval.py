"""Score a D-noLM checkpoint like eval_real.cmd_armd does for arm D (VN val/test score files + Nexar dev table), minus the text parts."""
import argparse, json, os, sys
from pathlib import Path
import torch
import config as C
import eval_real as ER
import arm_d as AD
import arm_d_nolm as NL

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--mode", required=True, choices=["none", "tiny"]); ap.add_argument("--out", required=True)
ap.add_argument("--r3-ckpt"); ap.add_argument("--code-dir", default="./work/code"); ap.add_argument("--vn", required=True); ap.add_argument("--cache", default="./work/vn224"); ap.add_argument("--clips224", default=C.CLIPS224)
a = ap.parse_args()
os.environ["NOLM_MODE"] = a.mode
S = C.student(); dev = torch.device("cuda")
ck = torch.load(a.ckpt, map_location="cpu"); assert ck.get("locked")
ns = argparse.Namespace(**ck["args"]); ns.r3_ckpt = a.r3_ckpt or ns.r3_ckpt; ns.code_dir = a.code_dir
m = NL.build(ns, dev); print(m.load_state_dict(ck["state"], strict=False).unexpected_keys[:3]); m.set_stage(2 if ns.stage == 2 else 1); m.eval()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); v = ck["variant"]
for part in ("val", "test"):
    clips, _ = ER.vn_clips(S, a.vn, f"{a.cache}_{part}", part)
    raw = AD.raw_scores(m, S, clips, dev)
    (out / f"armD_{part}.json").write_text(json.dumps(AD.to_vn_scores(raw, clips, v)))
nexar = S.load_cache(a.clips224, "val"); raw = AD.raw_scores(m, S, nexar, dev, stride_normal=1)
n_tr = sum(p.numel() for g in m.trainable()[:1] for p in g)
res = dict(variant=v, mode=a.mode, trainable_params_m=round(n_tr / 1e6, 2), dev_nexar=ER.dev_table(raw, nexar, dev, v))
(out / "armD_dev.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps({k: res[k] for k in ("variant", "mode", "trainable_params_m")}), res["dev_nexar"]["mAP_nexar"])
