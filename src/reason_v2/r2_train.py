"""v2 training: QLoRA r16 on Qwen3-VL-4B-Instruct (or --family smolvlm2), loss ONLY on the answer tokens, cosine LR, effective batch 16, early stop on dev loss + dev hazard accuracy.
  python r2_train.py --train DATA/samples_train.jsonl --dev DATA/samples_val.jsonl --root DATA --out OUT [--epochs 3] [--model-id ...] [--family qwen3vl]
Dev = VN val only (never test); source videos of train and dev are asserted disjoint. Each epoch: teacher-forced dev CE on a fixed val subset + greedy dev generation -> hazard accuracy (v1 metric) on a fixed val subset.
Selection: best dev hazard accuracy (ties -> lower dev CE); stop when neither dev CE nor dev hazard acc improved for `--patience` epochs. Adapters of every epoch + `best` are saved. Prints a projected total time after the first optimizer steps."""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import r2_common as C
import r2_model as M
K = C.K


class DS(torch.utils.data.Dataset):
    def __init__(s, rows, processor, root, a): s.rows, s.p, s.root, s.a = rows, processor, root, a
    def __len__(s): return len(s.rows)
    def __getitem__(s, i): return s.rows[i]


def make_collate(processor, root, a, seed):
    rng = random.Random(seed)
    return lambda rows: C.encode_train(processor, rows, root, a.mark, a.img_side, a.mark_dropout, rng)


@torch.no_grad()
def dev_eval(model, processor, rows, a, dev, ce_rows, gen_rows):
    model.eval(); tot, n = 0.0, 0
    for b in range(0, len(ce_rows), a.micro_batch):
        enc = C.encode_train(processor, ce_rows[b:b + a.micro_batch], a.root, a.mark, a.img_side).to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"): loss = model(**enc).loss
        tot += float(loss) * len(enc["input_ids"]); n += len(enc["input_ids"])
    texts = M.generate(model, processor, gen_rows, a.root, a.mark, a.img_side, a.eval_bs, a.max_new, dev)
    P = [K.parse(C.canon(t)) for t in texts]
    acc = float(np.mean([p is not None and p["hazard"] == r["hazard"] for p, r in zip(P, gen_rows)])) if gen_rows else 0.0
    return tot / max(n, 1), acc, float(np.mean([p is not None for p in P])) if P else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--family", default="qwen3vl", choices=list(C.MODELS)); ap.add_argument("--model-id", default=None); ap.add_argument("--no-quant", action="store_true", help="smoke / CPU: no 4-bit")
    ap.add_argument("--mark", default="both", choices=["box", "crop", "both", "none"]); ap.add_argument("--mark-dropout", type=float, default=0.0, help="prob. to train a row WITHOUT box/crop (robustness to a missing hint)")
    ap.add_argument("--img-side", type=int, default=448); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--micro-batch", type=int, default=2); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--lora-r", type=int, default=16); ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--patience", type=int, default=1); ap.add_argument("--dev-ce-rows", type=int, default=200); ap.add_argument("--dev-gen-rows", type=int, default=160); ap.add_argument("--eval-bs", type=int, default=8); ap.add_argument("--max-new", type=int, default=90)
    ap.add_argument("--max-minutes", type=float, default=150); ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reason-sources", default="teacher,note,template", help="v1 trained on all three; use `teacher` for a teacher-only run")
    a = ap.parse_args(argv); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = [r for r in K.read_jsonl(a.train) if r["reason_source"] in a.reason_sources.split(",")]; va = K.read_jsonl(a.dev)
    assert all(r["split"] == "train" for r in tr) and all(r["split"] == "val" for r in va), "train file must be split=train, dev file split=val (never test)"
    assert not ({r["source_video"] for r in tr} & {r["source_video"] for r in va}), "source video shared between train and dev"
    mid = a.model_id or C.MODELS[a.family]["id"]
    model, processor = M.load(mid, a.family, quant=not a.no_quant, trainable=True, lora_r=a.lora_r, lora_alpha=a.lora_alpha, device=dev.type)
    rs = random.Random(1); ce_rows = rs.sample(va, min(a.dev_ce_rows, len(va))); gen_rows = rs.sample(va, min(a.dev_gen_rows, len(va)))
    print("model", mid, M.trainable_report(model), "| train rows", len(tr), "dev rows", len(va), "| ce subset", len(ce_rows), "gen subset", len(gen_rows), flush=True)
    params = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_ep = math.ceil(len(tr) / (a.micro_batch * a.accum)); total = steps_ep * a.epochs; step = 0; t0 = time.time(); best = dict(acc=-1, ce=1e9, epoch=0); log = []; stale = 0; stop = False
    for ep in range(1, a.epochs + 1):
        model.train(); order = tr[:]; random.Random(a.seed + ep).shuffle(order)
        dl = torch.utils.data.DataLoader(DS(order, processor, a.root, a), batch_size=a.micro_batch, shuffle=False, num_workers=a.workers, collate_fn=make_collate(processor, a.root, a, a.seed * 100 + ep), persistent_workers=False)
        run, n, micro = 0.0, 0, 0
        for enc in dl:
            enc = enc.to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"): loss = model(**enc).loss
            (loss / a.accum).backward(); run += float(loss); n += 1; micro += 1
            if micro % a.accum == 0 or micro == len(dl):
                lr = a.lr * min(1.0, (step + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * step / max(total, 1)))
                for g in opt.param_groups: g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
                if step in (5, 20) or step % 25 == 0:
                    el = (time.time() - t0) / 60; print(f"step {step}/{total} loss {run / n:.4f} lr {lr:.2e} elapsed {el:.1f} min | projected train total {el / step * total:.0f} min (+dev evals)", flush=True)
                if a.max_steps and step >= a.max_steps: stop = True; break
                if (time.time() - t0) / 60 > a.max_minutes: print("time budget reached", flush=True); stop = True; break
        ce, acc, pr = dev_eval(model, processor, va, a, dev, ce_rows, gen_rows)
        row = dict(epoch=ep, train_loss=round(run / max(n, 1), 4), dev_ce=round(ce, 4), dev_hazard_acc=round(acc, 4), dev_parse_rate=round(pr, 4), minutes=round((time.time() - t0) / 60, 1)); log.append(row); print(json.dumps(row), flush=True)
        model.save_pretrained(out / f"adapter_ep{ep}")
        better_acc = acc > best["acc"] + 1e-9 or (abs(acc - best["acc"]) < 1e-9 and ce < best["ce"]); better_ce = ce < best["ce"] - 1e-9
        if better_acc: best = dict(acc=acc, ce=ce, epoch=ep); model.save_pretrained(out / "adapter_best")
        stale = 0 if (better_acc or better_ce) else stale + 1
        if stop or stale >= a.patience: break
    (out / "train_log.json").write_text(json.dumps(dict(best=best, log=log, args=vars(a), model=mid), indent=1)); print("BEST", best, flush=True)


if __name__ == "__main__":
    main()
