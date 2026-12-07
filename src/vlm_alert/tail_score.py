"""Score models on the AUTO-LABELLED second test set vn_tail_test_v1 (split 'tail_test'): builds the 224 clip cache like vn224 and writes one score file per model
(same {clip id: (times, risks)} format as eval_real students/armd) into --out. Students: eval_real.STUDENTS; arm D family: a checkpoint (+ optional model_obj for D-noLM).
  python tail_score.py --vn-tail ./work/vn_tail --out ./work/sc_tail --students --arm D=./work/D_2/D_2.pt [--arm NOLM_none=/path:none]
"""
import argparse, json, os, sys
from pathlib import Path
import torch

import config as C
import eval_real as ER

ap = argparse.ArgumentParser()
ap.add_argument("--vn-tail", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cache", default="./work/vn_tail224")
ap.add_argument("--code-dir", default="./work/code"); ap.add_argument("--r3-ckpt", default="./work/repo/eval/fcw/ckpt_local/AplusVN_probe_r3h.pt")
ap.add_argument("--students", action="store_true"); ap.add_argument("--arm", nargs="*", default=[], help="NAME=ckpt or NAME=ckpt:nolm_mode")
a = ap.parse_args()
sys.path.insert(0, a.code_dir)
import vn_finetune as V
S = C.student(); dev = torch.device("cuda"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
man = V.read_manifest(a.vn_tail)
for m in man:
    if m.get("fold") in ("", None): m["fold"] = 0
man = [m for m in man if m["split"] == "tail_test"]
S.build_cache(V.vn_rows(a.vn_tail, man, S.T_TRAIN), a.cache, workers=8)
clips = [c for c in V.with_labels(V.attach(S.load_cache(a.cache, "vn"), man), "positive", 0.0) if c["part"] == "tail_test"]
print("tail clips", len(clips), {k: sum(c["cls"] == k for c in clips) for k in ("crash", "near_miss", "normal")}, flush=True)
if a.students:
    for name, (kind, path) in ER.STUDENTS.items():
        f = out / f"{name.split(' ')[0].replace('+', 'plus')}.json"
        if f.exists() or not Path(path).exists(): print("skip/missing", name); continue
        if kind == "probe":
            import kdvn_badas as K
            m = K.make_model(None, dev, code_dir=a.code_dir); m.load_state_dict(torch.load(path, map_location="cpu"), strict=False); m.net.with_cp = False
        else:
            m = S.Student(None, code_dir=a.code_dir); m.load_state_dict(torch.load(path, map_location="cpu"))
        f.write_text(json.dumps(V.score_clips(S, m.to(dev).eval(), clips, dev))); print("scored", name, flush=True)
        del m; torch.cuda.empty_cache()
if a.arm:
    import arm_d as AD
    for spec in a.arm:
        name, p = spec.split("=", 1); ck_path, _, mode = p.partition(":")
        f = out / f"{name}.json"
        if f.exists(): print("skip", name); continue
        ck = torch.load(ck_path, map_location="cpu"); assert ck.get("locked")
        ns = argparse.Namespace(**ck["args"]); ns.r3_ckpt = a.r3_ckpt; ns.code_dir = a.code_dir
        if mode:
            os.environ["NOLM_MODE"] = mode; import arm_d_nolm as NL; model = NL.build(ns, dev)
        else:
            model = AD.build_real(ns, dev)
        model.load_state_dict(ck["state"], strict=False); model.set_stage(2 if ns.stage == 2 else 1); model.eval()
        raw = AD.raw_scores(model, S, clips, dev)
        f.write_text(json.dumps(AD.to_vn_scores(raw, clips, ck["variant"]))); print("scored", name, ck["variant"], flush=True)
        del model; torch.cuda.empty_cache()
