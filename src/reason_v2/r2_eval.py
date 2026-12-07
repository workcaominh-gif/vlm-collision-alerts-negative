"""Evaluate v2 (fine-tuned adapter) or the zero-shot base model with the SAME prompt on VN val/test sample rows. Metrics = v1's eval_text.metrics (hazard/action/side/where/advice accuracy, majority baselines, distinct sentences, ...).
  python r2_eval.py --name ft --adapter OUT/adapter_best --samples DATA/samples_test.jsonl --split test --root DATA --train-samples DATA/samples_train.jsonl --out OUT/eval_test_ft
  python r2_eval.py --name zeroshot --samples ... (no --adapter)
Writes metrics.json, generations.jsonl (id, label fields, gt text, raw + canonical prediction). The test split is only run on final, locked adapters."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import r2_common as C
import r2_model as M
K = C.K


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ft"); ap.add_argument("--adapter", default=None); ap.add_argument("--samples", required=True); ap.add_argument("--split", required=True, choices=["val", "test"]); ap.add_argument("--root", required=True)
    ap.add_argument("--train-samples", default=None); ap.add_argument("--out", required=True); ap.add_argument("--family", default="qwen3vl", choices=list(C.MODELS)); ap.add_argument("--model-id", default=None); ap.add_argument("--no-quant", action="store_true")
    ap.add_argument("--mark", default="both", choices=["box", "crop", "both", "none"]); ap.add_argument("--img-side", type=int, default=448); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--max-new", type=int, default=90)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--latency-n", type=int, default=10)
    a = ap.parse_args(argv); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = K.read_jsonl(a.samples)[: a.limit or None]; assert all(r["split"] == a.split for r in rows)
    tr = [r for r in K.read_jsonl(a.train_samples)] if a.train_samples else []
    mid = a.model_id or C.MODELS[a.family]["id"]; model, processor = M.load(mid, a.family, quant=not a.no_quant, adapter=a.adapter, device=dev.type)
    M.generate(model, processor, rows[:2], a.root, a.mark, a.img_side, 2, 8, dev)     # warm-up
    t0 = time.time(); raw = M.generate(model, processor, rows, a.root, a.mark, a.img_side, a.bs, a.max_new, dev); batched = (time.time() - t0) / max(len(rows), 1)
    texts = [C.canon(t) for t in raw]; m = ET_metrics(rows, texts, tr)
    t1 = time.time(); k = min(a.latency_n, len(rows))
    for r in rows[:k]: M.generate(model, processor, [r], a.root, a.mark, a.img_side, 1, a.max_new, dev)
    m.update(name=a.name, model=mid, adapter=a.adapter, split=a.split, mark=a.mark, img_side=a.img_side, seconds_per_sample_batched=round(batched, 3), ms_per_sample_batch1=round((time.time() - t1) / max(k, 1) * 1000, 0),
             device=(torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"), raw_parse_rate=round(float(np.mean([K.parse(t) is not None for t in raw])), 4) if raw else 0.0)
    K.write_jsonl(out / "generations.jsonl", [dict(id=r["id"], hazard=r["hazard"], where=r["where"], action=r["action"], advice=r["advice"], gt=r["text"], reason_source=r["reason_source"], raw=t, pred=c, last_frame=r["frames"][-1]) for r, t, c in zip(rows, raw, texts)])
    (out / "metrics.json").write_text(json.dumps(m, indent=1)); print(json.dumps(m, indent=1))


def ET_metrics(rows, texts, tr):
    return C.ET.metrics(rows, texts, None, tr)


if __name__ == "__main__":
    main()
