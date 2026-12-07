"""Table of train.py runs in a folder: best dev mAP (epoch, variant) per run, and per-variant bests."""
import json, sys, glob
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f))
    if "best" not in d or "log" not in d: continue
    pv = {v: max(r[v] for r in d["log"]) for v in ("alert", "risk", "alert+observe")}
    rows.append((d["best"]["score"], f.split("/")[-1][:-5], d["best"]["epoch"], d["best"]["variant"], len(d["log"]), pv))
for s, n, e, v, ne, pv in sorted(rows, reverse=True):
    print(f"{n:28s} mAP {s:.4f} ep{e:<2d} {v:14s} ran {ne:2d} ep | best per variant " + " ".join(f"{k}={x:.3f}" for k, x in pv.items()))
