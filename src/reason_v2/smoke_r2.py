"""CPU end-to-end smoke with a TINY random Qwen3-VL (hf: tiny-random/qwen3-vl, 25 MB, same architecture/tokenizer/chat template as the real model; outputs are gibberish by design).
Proves: data builder (real mp4 clips if the DATA is mounted, else synthetic), collate, answer-only loss mask, LoRA wiring, 3 train steps, adapter save/load, generation, metrics, report.
  python smoke_r2.py [--video-root DIR] [--tiny-id tiny-random/qwen3-vl] [--keep DIR]"""
import argparse, tempfile
from pathlib import Path
import numpy as np
import r2_common as C
import r2_data, r2_train, r2_eval, r2_report
K = C.K
DATA = "./data/vn-finetune"


def synth_videos(root, man, clips):
    import cv2
    for c in clips:
        m = man[c]; p = Path(root) / m["file"]; p.parent.mkdir(parents=True, exist_ok=True)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), float(m["fps"]), (320, 180))
        for i in range(int(m["frames"])):
            f = np.full((180, 320, 3), 90, np.uint8); x = 10 + (i * 3) % 250; f[60:120, x:x + 50] = (30, 30, 200); w.write(f)
        w.release()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--video-root", default=DATA); ap.add_argument("--tiny-id", default="tiny-random/qwen3-vl"); ap.add_argument("--keep", default=None); a = ap.parse_args()
    tmp = Path(a.keep or tempfile.mkdtemp(prefix="r2smoke_")); tmp.mkdir(exist_ok=True, parents=True); V1 = C.HERE / "v1_samples"
    man = {m["clip"]: m for m in K.read_jsonl(V1 / "manifest.jsonl")}; files = dict(train="samples_train_teacher.jsonl", val="samples_val.jsonl", test="samples_test.jsonl")
    pick = {}
    for s, n in (("train", 3), ("val", 2), ("test", 2)):          # clips that have a culprit box (exercise box + crop); train also gets one calm clip
        rr = K.read_jsonl(V1 / files[s]); cl = []
        for r in rr:
            if r["clip"] in cl or len(cl) >= n: continue
            if r["box"] or (s == "train" and r["hazard"] == "none" and len(cl) == n - 1) or (s != "train" and r["hazard"] != "none" and C.sample_frames(man[r["clip"]], r)): cl.append(r["clip"])
        pick[s] = cl; K.write_jsonl(tmp / f"v1_{s}.jsonl", [r for r in rr if r["clip"] in cl])
    real = all(Path(a.video_root, man[c]["file"]).exists() for s in pick for c in pick[s]); vroot = a.video_root if real else str(tmp / "synth")
    if not real: synth_videos(vroot, man, [c for s in pick for c in pick[s]])
    print("video root:", vroot, "(real clips)" if real else "(synthetic clips)", flush=True)
    data = tmp / "data"
    for s in ("train", "val", "test"): r2_data.main(["--samples", str(tmp / f"v1_{s}.jsonl"), "--split", s, "--video-root", vroot, "--out", str(data)])
    tr = K.read_jsonl(data / "samples_train.jsonl"); from PIL import Image
    r0 = next(r for r in tr if r["box"]); print("stored frame size", Image.open(data / r0["frames"][-1]).size, "| crop", r0["crop"], "| rows", len(tr))
    out = tmp / "out"
    r2_train.main(["--train", str(data / "samples_train.jsonl"), "--dev", str(data / "samples_val.jsonl"), "--root", str(data), "--out", str(out), "--model-id", a.tiny_id, "--no-quant", "--epochs", "1", "--micro-batch", "2", "--accum", "1",
                   "--max-steps", "3", "--workers", "0", "--img-side", "224", "--dev-ce-rows", "4", "--dev-gen-rows", "4", "--eval-bs", "2", "--max-new", "12", "--lr", "1e-3"])
    for name, ad in (("zeroshot", None), ("ft", str(out / "adapter_best"))):
        r2_eval.main(["--name", name, "--samples", str(data / "samples_test.jsonl"), "--split", "test", "--root", str(data), "--train-samples", str(data / "samples_train.jsonl"), "--out", str(out / f"eval_test_{name}"),
                      "--model-id", a.tiny_id, "--no-quant", "--img-side", "224", "--bs", "2", "--max-new", "12", "--latency-n", "2"] + (["--adapter", ad] if ad else []))
    r2_report.main(["--run", f"zeroshot={out / 'eval_test_zeroshot'}", "--run", f"ft={out / 'eval_test_ft'}", "--out", str(out / "report_test.md"), "--n", "3", "--v1", str(V1 / "v1_val_metrics.json")])
    print("\nSMOKE_R2 OK  (tmp:", tmp, ")")


if __name__ == "__main__":
    main()
