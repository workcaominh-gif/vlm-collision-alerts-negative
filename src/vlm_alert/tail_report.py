"""Report on the AUTO-LABELLED second test set vn_tail_test_v1 (labels from two model agents, test-only sources; NOT human-labelled).
Thresholds are fixed from VN VAL exactly as in the main table: for each model the most sensitive threshold whose VAL false-alert rate is <= the reference's (R3h) at 0.9 / 0.971.
Recall + lead on tail-set events (POOLED_TAIL n=14 and HEAD n=18 by eval_real.build_slices) and on the combined tail (tail-set tail + the main VN test's pooled-tail events), cluster-bootstrap CIs
over source videos. The FA axis of the curve metrics comes from the MAIN VN-test normals; the tail set's own normals are short compilation segments and are reported separately (alerts per clip).
  python tail_report.py --vn VNDIR --vn-tail TAILDIR --hazard-dir DIR --main-scores DIR(sc) --tail-scores DIR(sc_tail) --models R3h=.. --out report_tail.json
"""
import argparse, json
from pathlib import Path
import numpy as np

import eval_real as ER
import vn_curve as VC

ap = argparse.ArgumentParser()
ap.add_argument("--vn", required=True); ap.add_argument("--vn-tail", required=True); ap.add_argument("--hazard-dir", required=True)
ap.add_argument("--models", nargs="+", required=True, help="NAME=mainval.json,maintest.json,tailscores.json"); ap.add_argument("--reference", default="R3h")
ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--tail-actions", default="literal", choices=["none", "literal", "normalised"], help="how the tail set's agent-agreed `action` enters the tail rule: literal (strings as in the tail manifest, e.g. cut-in), normalised (- -> _ so cut-in == the main data's cut_in), none (hit type + time of day only)")
a = ap.parse_args()
man = [json.loads(l) for l in (Path(a.vn) / "manifest.jsonl").read_text().splitlines() if l.strip()]
tman = [json.loads(l) for l in (Path(a.vn_tail) / "manifest.jsonl").read_text().splitlines() if l.strip()]
hz = {}
for f in Path(a.hazard_dir).glob("*.jsonl"):
    for l in f.read_text().splitlines():
        if l.strip(): r = json.loads(l); hz[r["clip"]] = r
if a.tail_actions != "none":
    for m in tman:   # the tail set's own labels play the role of hazard_label for its clips
        act = (m.get("action") or "")
        if a.tail_actions == "normalised": act = act.replace("-", "_")
        hz[m["clip"]] = dict(clip=m["clip"], hazard_type=m.get("hit") or None, hazard_action=act or None)
mk = lambda m: dict(id=m["clip"], cls=m["class"], source_video=m["source_video"], source_kind=m["source_kind"])   # noqa: E731
test = [mk(m) for m in man if m["split"] == "test" and int(m["usable"]) and not int(m.get("foreign") or 0) and (m["class"] == "normal" or m["confidence"] in ("", None) or float(m["confidence"]) >= 0.5)]
val = [mk(m) for m in man if m["split"] == "val" and int(m["usable"])]
tail = [mk(m) for m in tman if int(m["usable"])]
models = {}
for spec in a.models:
    n, p = spec.split("=", 1); v, t, tl = p.split(",")
    models[n] = dict(val=ER.load_scores(v), test=ER.load_scores(t), tail=ER.load_scores(tl))
MV = {n: VC.mats(m["val"], val) for n, m in models.items()}; MT = {n: VC.mats(m["test"], test) for n, m in models.items()}; MX = {n: VC.mats(m["tail"], tail) for n, m in models.items()}
ref = a.reference
fa_v = {n: VC.curve(MV[n])[0] for n in models}
target = {t: float(fa_v[ref][VC.gi(t)]) for t in (0.9, 0.971)}
allman = man + tman
ev_main, ev_tail = MT[ref]["ev"], MX[ref]["ev"]
sl_main, meta = ER.build_slices(ev_main, allman, hz)
sl_tail, _ = ER.build_slices(ev_tail, allman, hz)
tail_main, tail_t, head_t = sl_main["POOLED_TAIL"], sl_tail["POOLED_TAIL"], sl_tail["HEAD (not tail)"]
by = {m["clip"]: m for m in tman}
G_main = np.array([c["source_video"] for c in ev_main]); G_tail = np.array([c["source_video"] for c in ev_tail])


def jidx(n, t):
    ok = np.nonzero(fa_v[n] <= target[t])[0]
    return int(ok.min()) if len(ok) else len(VC.GRID) - 1


def boot_rows(H_list, G_list, B):
    """cluster bootstrap of the mean hit over the union of rows from several event sets (resample source videos)."""
    H = np.concatenate(H_list); G = np.concatenate(G_list); u = np.unique(G); idx = [np.nonzero(G == g)[0] for g in u]; rng = np.random.default_rng(0)
    v = [H[np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])].mean() for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def lead_med(L):
    L = L[np.isfinite(L)]
    return float(np.median(L)) if len(L) else None


res = dict(tail_actions=a.tail_actions, tail_categories=sorted(meta["tail_categories"]), set="vn_tail_test_v1 (AUTO-LABELLED: two model agents agreed; test-only sources; not human-labelled)", n_tail_set_events=len(ev_tail), pooled_tail_n=int(len(tail_t)), head_n=int(len(head_t)),
           main_test_pooled_tail_n=int(len(tail_main)), combined_tail_n=int(len(tail_t) + len(tail_main)), verdict_combined=ER.verdict(len(tail_t) + len(tail_main)),
           matched_target_val_fa_per_h=target, models={})
for n in models:
    r = {}
    for t in (0.9, 0.971):
        j = jidx(n, t); Hx, Lx, Hm, Lm = MX[n]["H"][:, j], MX[n]["L"][:, j], MT[n]["H"][:, j], MT[n]["L"][:, j]
        cells = {"tail_set_POOLED_TAIL": (Hx[tail_t], Lx[tail_t], [Hx[tail_t]], [G_tail[tail_t]]), "tail_set_HEAD": (Hx[head_t], Lx[head_t], [Hx[head_t]], [G_tail[head_t]]),
                 "combined_tail (tail set + main test)": (np.r_[Hx[tail_t], Hm[tail_main]], np.r_[Lx[tail_t], Lm[tail_main]], [Hx[tail_t], Hm[tail_main]], [G_tail[tail_t], G_main[tail_main]]),
                 "tail_set_ALL events": (Hx, Lx, [Hx], [G_tail])}
        row = dict(thr=float(VC.GRID[j]))
        for k, (H, Lg, Hl, Gl) in cells.items():
            row[k] = dict(n=int(len(H)), recall=float(H.mean()) if len(H) else None, ci=boot_rows(Hl, Gl, a.boot) if len(H) > 1 else None, lead_median_s_over_hits=lead_med(Lg))
        K = MX[n]["K"][:, j]; nn = len(K)
        row["tail_set_normals"] = dict(n_clips=int(nn), alerts_per_clip=float(K.sum() / max(nn, 1)), share_clips_with_alert=float((K > 0).mean()) if nn else None, note="short compilation segments: NOT alerts/h, shown separately")
        r[str(t)] = row
    # curve metrics: recall from tail-set events (by threshold) vs FA/h from the MAIN VN-test normals
    fa_main = VC.curve(MT[n])[0]
    for k, idx in (("tail_set_POOLED_TAIL", tail_t), ("tail_set_HEAD", head_t)):
        r[f"curve_{k}"] = VC.summ(fa_main, MX[n]["H"][idx].mean(0))
    r["curve_combined_tail"] = VC.summ(fa_main, np.concatenate([MX[n]["H"][tail_t], MT[n]["H"][tail_main]]).mean(0))
    res["models"][n] = r
# per-event table (tail-set pooled tail + the main test's tail events) at the matched-0.9 operating point
def cats(m): return dict(cls=m["class"], hit=m.get("hit"), tod=m.get("time_of_day"), action=m.get("action") or "")


rows = []
for i in list(tail_t):
    c = ev_tail[i]; m = by[c["id"]]
    rows.append(dict(set="tail_set", clip=c["id"], **cats(m), models={n: dict(hit=bool(MX[n]["H"][i, jidx(n, 0.9)]), lead=(None if not np.isfinite(MX[n]["L"][i, jidx(n, 0.9)]) else round(float(MX[n]["L"][i, jidx(n, 0.9)]), 2))) for n in models}))
bym = {m["clip"]: m for m in man}
for i in list(tail_main):
    c = ev_main[i]; m = bym[c["id"]]
    rows.append(dict(set="main_test", clip=c["id"], **cats(m), models={n: dict(hit=bool(MT[n]["H"][i, jidx(n, 0.9)]), lead=(None if not np.isfinite(MT[n]["L"][i, jidx(n, 0.9)]) else round(float(MT[n]["L"][i, jidx(n, 0.9)]), 2))) for n in models}))
res["per_event_tail_at_matched_0.9"] = rows
Path(a.out).write_text(json.dumps(res, indent=1, default=float))
f2 = lambda c: "-" if c["recall"] is None else f"{c['recall']:.2f} [{c['ci'][0]:.2f},{c['ci'][1]:.2f}] n={c['n']}" if c["ci"] else f"{c['recall']:.2f} n={c['n']}"   # noqa: E731
L = [f"AUTO-LABELLED second test set. Tail-set events {len(ev_tail)}: POOLED_TAIL {len(tail_t)}, HEAD {len(head_t)}; combined tail (+ main test's {len(tail_main)}) n={len(tail_t) + len(tail_main)} -> {res['verdict_combined']}", ""]
for t in ("0.9", "0.971"):
    L += [f"Operating point matched to R3h's VAL FA/h at thr {t} (thresholds from VN val):", "| model | thr | POOLED_TAIL (n=14) recall [CI] | HEAD (n=18) | combined tail | lead med (s, hits) combined | tail-set normals: alerts/clip |", "|---|---|---|---|---|---|---|"]
    for n, r in res["models"].items():
        x = r[t]; cb = x["combined_tail (tail set + main test)"]
        L.append(f"| {n} | {x['thr']:.3f} | {f2(x['tail_set_POOLED_TAIL'])} | {f2(x['tail_set_HEAD'])} | {f2(cb)} | {cb['lead_median_s_over_hits']} | {x['tail_set_normals']['alerts_per_clip']:.2f} |")
    L.append("")
L += ["Curve (recall on tail events vs FA/h from MAIN VN-test normals), AUC 0-50 FA/h: POOLED_TAIL | HEAD | combined tail"]
for n, r in res["models"].items():
    L.append(f"- {n}: {r['curve_tail_set_POOLED_TAIL']['auc50']:.3f} | {r['curve_tail_set_HEAD']['auc50']:.3f} | {r['curve_combined_tail']['auc50']:.3f}")
L += ["", "Per-event (tail) at the matched-0.9 point: hit(+lead s) / miss per model", "| set | clip | class | hit type | tod | action | " + " | ".join(models) + " |", "|" + "---|" * (6 + len(models))]
for e in rows:
    L.append(f"| {e['set']} | {e['clip']} | {e['cls']} | {e['hit']} | {e['tod']} | {e['action']} | " + " | ".join(("HIT " + str(e['models'][n]['lead'])) if e["models"][n]["hit"] else "miss" for n in models) + " |")
Path(a.out).with_suffix(".md").write_text("\n".join(L)); print("\n".join(L))
