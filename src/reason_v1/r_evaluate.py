"""Evaluate arm R on VN val or test samples (held-out; official Nexar test is never read). Writes metrics json, generations jsonl, 20-clip sheet, latency.
  python r_evaluate.py --ckpt OUT/armR.pt --samples samples_val.jsonl --split val --out OUT/eval_val [--limit N] [--train-samples samples_train.jsonl]
Run twice (heat on / --no-heat checkpoint) for the heat ablation. Generation is meant to run only when the FCW risk >= warn (cheap path stays the FCW score); here every sample is generated."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import common as K
import eval_text as ET
import r_model as M
import r_train as TR


def run(model, rows, idx, dev, bs=8, max_new=80):
    texts, heats = [], []
    model.eval()
    for b in range(0, len(rows), bs):
        part = rows[b:b + bs]; t, h = model.generate(TR.batch_x(part, idx, dev), max_new=max_new)
        texts += t; heats += [x.float().cpu().numpy() for x in h] if h is not None else [None] * len(part)
    return texts, (None if heats and heats[0] is None else heats)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--samples", required=True); ap.add_argument("--split", default="val", choices=["val", "test"]); ap.add_argument("--train-samples"); ap.add_argument("--cache", default=K.P["vn_cache"])
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--sheet-n", type=int, default=20); ap.add_argument("--trunk-ckpt"); ap.add_argument("--lm", default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    ap.add_argument("--no-heat", action="store_true"); ap.add_argument("--n-tokens", type=int, default=64); ap.add_argument("--lora-rank", type=int, default=16); ap.add_argument("--model-obj", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False) if a.ckpt else None
    if sd:
        assert sd.get("locked"); a.no_heat = not sd["cfg"]["use_heat"]; a.trunk_ckpt = a.trunk_ckpt or sd["trunk_ckpt"]
    model = M.build_real(a, dev) if a.model_obj is None else __import__(a.model_obj, fromlist=["build"]).build(a, dev)
    if sd: print("load:", model.load_state_dict(sd["state"], strict=False).unexpected_keys[:3], flush=True); assert model.check_trunk()[1] == sd["trunk_hash"], "trunk hash differs from training"
    idx = K.cache_index(a.cache); rows = [r for r in K.read_jsonl(a.samples) if r["clip"] in idx]
    assert all(r["split"] == a.split for r in rows); rows = rows[: a.limit or None]
    tr_rows = K.read_jsonl(a.train_samples) if a.train_samples else []
    t0 = time.time(); texts, heats = run(model, rows, idx, dev); gen_s = time.time() - t0
    m = ET.metrics(rows, texts, heats, tr_rows); m["generate_seconds_per_sample_batched"] = round(gen_s / max(len(rows), 1), 3); m["heat"] = "off" if a.no_heat else "on"
    x1 = TR.batch_x(rows[:1], idx, dev); m["latency_ms_batch1"] = {k: round(v, 1) for k, v in model.timed(x1).items()}
    m["device"] = str(dev); m["phone_estimate"] = "U: not measured; see README"
    K.write_jsonl(out / "generations.jsonl", [dict(id=r["id"], gt=r["text"], pred=t) for r, t in zip(rows, texts)])
    pick = np.random.default_rng(0).permutation(len(rows))[: a.sheet_n]; items = []
    for i in pick:
        r = rows[i]; e = K.end_frame(idx[r["clip"]], r); items.append(dict(frame=K.window(idx[r["clip"]], e)[-1], heat=None if heats is None else heats[i], box=r.get("box"), id=r["id"], gt=r["text"], pred=texts[i] or "(empty)"))
    m["sheet"] = ET.make_sheet(items, out / "sheet_20.jpg"); (out / "metrics.json").write_text(json.dumps(m, indent=1)); print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
