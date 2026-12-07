"""VN headline report (replaces the 0.5/1/2 FA/h budgets, which no model reaches on this data): event-recall vs false-alerts-per-hour CURVE on VN.
Per model: recall at 10 / 25 / 50 FA/h and the normalised area under the curve 0-50 FA/h (no threshold is tuned on test: the curve sweeps all thresholds);
fixed thresholds 0.9 and 0.971 (recall, FA/h, median lead) for every model, plus MATCHED-FA operating points: for every model the threshold that gives, on VN VAL normals,
the same FA/h as the reference model (R3h) at 0.9 and at 0.971, applied to VN TEST; cluster-bootstrap CIs (resample source videos; normals and events jointly) for FA/h and recall;
slices (pooled tail / head / R3-missed / every category) with the same curve summary and n; first-1.0-s-excluded and one-alert-per-clip variants of FA/h.
  python vn_curve.py --vn DIR --hazard-dir DIR --models R3h=sc/R3h_val.json,sc/R3h_test.json ... --out report_vn.json
"""
import argparse, json
from pathlib import Path
import numpy as np

import eval_real as ER

GRID = np.unique(np.r_[np.linspace(0.02, 0.98, 97), np.linspace(0.98, 0.9999, 40)])
GRID = np.unique(np.r_[GRID, 0.9, 0.971, 0.995])


def mats(scores, clips, warm=0.0, dedup=False):
    """K [n_normal, n_thr] alert counts, hrs [n_normal], H [n_event, n_thr] hits, lead [n_event, n_thr] first-crossing seconds before impact (nan = miss)."""
    nor = [c for c in clips if c["cls"] == "normal" and c["id"] in scores]; ev = [c for c in clips if c["cls"] != "normal" and c["id"] in scores]
    K = np.zeros((len(nor), len(GRID))); hrs = np.zeros(len(nor))
    for i, c in enumerate(nor):
        t, r = np.asarray(scores[c["id"]][0]), np.asarray(scores[c["id"]][1]); hrs[i] = len(r) * 2 / 8 / 3600
        ab = r[:, None] >= GRID[None]
        rise = np.concatenate([ab[:1], ab[1:] & ~ab[:-1]], 0)
        if warm > 0: rise = rise & (t >= t[0] + warm)[:, None]
        k = rise.sum(0)
        K[i] = np.minimum(k, 1) if dedup else k
    H = np.zeros((len(ev), len(GRID)), bool); L = np.full((len(ev), len(GRID)), np.nan)
    for i, c in enumerate(ev):
        t, r = np.asarray(scores[c["id"]][0]), np.asarray(scores[c["id"]][1]); m = t <= 0
        ab = (r[m][:, None] >= GRID[None]); H[i] = ab.any(0)
        first = np.where(ab.any(0), ab.argmax(0), 0); L[i] = np.where(ab.any(0), -t[m][first], np.nan)
    return dict(K=K, hrs=hrs, H=H, L=L, nor=nor, ev=ev)


def summ(fa, rec, top=50.0):
    def at(b):
        ok = fa <= b
        return float(rec[ok].max()) if ok.any() else 0.0
    return dict(auc50=float(np.mean([at(b) for b in np.linspace(0, top, 101)])), rec10=at(10.0), rec25=at(25.0), rec50=at(50.0))


def curve(M, ni=None, ei=None):
    ni = np.arange(len(M["hrs"])) if ni is None else ni; ei = np.arange(len(M["H"])) if ei is None else ei
    fa = M["K"][ni].sum(0) / max(M["hrs"][ni].sum(), 1e-9); rec = M["H"][ei].mean(0) if len(ei) else np.zeros(len(GRID))
    return fa, rec


def boot(M, fn, B=1000, seed=0, ev_idx=None):
    """cluster bootstrap over source videos: resample the clusters present among normals and events together."""
    rng = np.random.default_rng(seed)
    gn = np.array([c["source_video"] for c in M["nor"]]); ge = np.array([c["source_video"] for c in M["ev"]])
    ev_idx = np.arange(len(ge)) if ev_idx is None else ev_idx
    u = np.unique(np.r_[gn, ge[ev_idx]]); inn = {g: np.nonzero(gn == g)[0] for g in u}; ine = {g: ev_idx[np.nonzero(ge[ev_idx] == g)[0]] for g in u}
    out = []
    for _ in range(B):
        pick = u[rng.integers(0, len(u), len(u))]
        ni = np.concatenate([inn[g] for g in pick]); ei = np.concatenate([ine[g] for g in pick])
        out.append(fn(ni, ei))
    out = np.array(out, float)
    return np.nanpercentile(out, [2.5, 97.5], axis=0)


def gi(thr): return int(np.argmin(np.abs(GRID - thr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vn", required=True); ap.add_argument("--hazard-dir", required=True); ap.add_argument("--models", nargs="+", required=True, help="NAME=val.json,test.json")
    ap.add_argument("--reference", default="R3h"); ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    man = [json.loads(l) for l in (Path(a.vn) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    hz = {}
    for f in Path(a.hazard_dir).glob("*.jsonl"):
        for l in f.read_text().splitlines():
            if l.strip(): r = json.loads(l); hz[r["clip"]] = r
    mk = lambda m: dict(id=m["clip"], cls=m["class"], source_video=m["source_video"], source_kind=m["source_kind"])   # noqa: E731
    test = [mk(m) for m in man if m["split"] == "test" and int(m["usable"]) and not int(m.get("foreign") or 0) and (m["class"] == "normal" or m["confidence"] in ("", None) or float(m["confidence"]) >= 0.5)]
    val = [mk(m) for m in man if m["split"] == "val" and int(m["usable"])]
    models = {}
    for spec in a.models:
        n, p = spec.split("=", 1); vp, tp = p.split(",")
        models[n] = dict(val=ER.load_scores(vp), test=ER.load_scores(tp))
    res = dict(n_test_events=sum(c["cls"] != "normal" for c in test), n_test_normals=sum(c["cls"] == "normal" for c in test), models={})
    MV = {n: mats(m["val"], val) for n, m in models.items()}; MT = {n: mats(m["test"], test) for n, m in models.items()}
    ref = a.reference
    # reference FA/h on val at 0.9 / 0.971 -> matched thresholds for every model (chosen on VAL normals only)
    fa_v = {n: curve(MV[n])[0] for n in models}
    target = {t: float(fa_v[ref][gi(t)]) for t in (0.9, 0.971)}
    for n in models:
        M = MT[n]; fa, rec = curve(M); r = dict(test_hours=float(M["hrs"].sum()), summary=summ(fa, rec))
        fn_sum = lambda ni, ei, M=M: np.array(list(summ(*curve(M, ni, ei)).values()))   # noqa: E731
        ci = boot(M, fn_sum, a.boot); r["summary_ci"] = {k: [float(ci[0][i]), float(ci[1][i])] for i, k in enumerate(("auc50", "rec10", "rec25", "rec50"))}
        r["fixed"] = {}
        for t in (0.9, 0.971):
            j = gi(t); ci2 = boot(M, lambda ni, ei, j=j, M=M: np.array([curve(M, ni, ei)[0][j], curve(M, ni, ei)[1][j]]), a.boot)
            ld = M["L"][:, j]
            r["fixed"][str(t)] = dict(fa_per_h=float(fa[j]), fa_ci=[float(ci2[0][0]), float(ci2[1][0])], recall=float(rec[j]), recall_ci=[float(ci2[0][1]), float(ci2[1][1])], lead_median_s=(float(np.nanmedian(ld)) if np.isfinite(ld).any() else None))
        r["matched_fa_to_ref"] = {}
        for t in (0.9, 0.971):
            fv = fa_v[n]; ok = np.nonzero(fv <= target[t])[0]; j = int(ok.max()) if len(ok) else len(GRID) - 1   # lowest threshold whose VAL FA/h <= the reference's
            ok = np.nonzero(fv <= target[t])[0]; j = int(GRID_IDX_MIN(ok)) if len(ok) else len(GRID) - 1
            ci2 = boot(M, lambda ni, ei, j=j, M=M: np.array([curve(M, ni, ei)[0][j], curve(M, ni, ei)[1][j]]), a.boot); ld = M["L"][:, j]
            r["matched_fa_to_ref"][str(t)] = dict(target_val_fa_per_h=target[t], thr=float(GRID[j]), test_fa_per_h=float(fa[j]), test_fa_ci=[float(ci2[0][0]), float(ci2[1][0])], recall=float(rec[j]),
                                                   recall_ci=[float(ci2[0][1]), float(ci2[1][1])], lead_median_s=(float(np.nanmedian(ld)) if np.isfinite(ld).any() else None))
        # artefact checks (FA/h at the fixed thresholds)
        Mw, Md = mats(models[n]["test"], test, warm=1.0), mats(models[n]["test"], test, dedup=True)
        r["artefacts_fa_per_h"] = {str(t): dict(base=float(fa[gi(t)]), warm1s=float(curve(Mw)[0][gi(t)]), dedup=float(curve(Md)[0][gi(t)])) for t in (0.9, 0.971)}
        res["models"][n] = r
    # slices (events only; FA axis from all normals)
    by = {m["clip"]: m for m in man}
    ev = MT[ref]["ev"]; j90 = gi(0.9)
    ref_hit = MT[ref]["H"][:, j90]
    sl, meta = ER.build_slices(ev, man, hz, ref_hit); res["meta"] = meta; res["slices"] = {}
    for s, idx in sl.items():
        row = dict(n=int(len(idx)), verdict=ER.verdict(len(idx)), models={})
        for n in models:
            M = MT[n]; fa = curve(M)[0]; rec = M["H"][idx].mean(0) if len(idx) else np.zeros(len(GRID))
            ci = boot(M, lambda ni, ei, M=M: np.array(list(summ(curve(M, ni, ei)[0], M["H"][ei].mean(0) if len(ei) else np.zeros(len(GRID))).values())), a.boot // 2, ev_idx=idx) if len(idx) > 1 else None
            row["models"][n] = dict(summary=summ(fa, rec), auc50_ci=([float(ci[0][0]), float(ci[1][0])] if ci is not None else None))
        res["slices"][s] = row
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    f = lambda ci: f"[{ci[0]:.2f},{ci[1]:.2f}]"   # noqa: E731
    L = [f"VN TEST: {res['n_test_events']} events, {res['n_test_normals']} normals ({MT[ref]['hrs'].sum():.2f} h). Curve metrics need no tuned threshold. 0.5/1/2 FA/h: no model reaches them on this data.", "",
         "| model | AUC 0-50 FA/h [CI] | rec@10 | rec@25 | rec@50 | thr 0.9: FA/h [CI] / recall / lead | thr 0.971: FA/h / recall / lead | matched to R3h@0.9 (test FA/h, recall [CI], lead) | matched to R3h@0.971 |", "|" + "---|" * 9]
    for n, r in res["models"].items():
        s, fx, mt = r["summary"], r["fixed"], r["matched_fa_to_ref"]
        c = lambda d: f"{d['fa_per_h']:.1f} {f(d['fa_ci'])} / {d['recall']:.2f} / {d['lead_median_s'] if d['lead_median_s'] is None else round(d['lead_median_s'], 2)}"   # noqa: E731
        m = lambda d: f"{d['test_fa_per_h']:.1f} / {d['recall']:.2f} {f(d['recall_ci'])} / {d['lead_median_s'] if d['lead_median_s'] is None else round(d['lead_median_s'], 2)}"   # noqa: E731
        L.append(f"| {n} | {s['auc50']:.3f} {f(r['summary_ci']['auc50'])} | {s['rec10']:.2f} | {s['rec25']:.2f} | {s['rec50']:.2f} | {c(fx['0.9'])} | {c(fx['0.971'])} | {m(mt['0.9'])} | {m(mt['0.971'])} |")
    L += ["", "FA/h at 0.9 / 0.971, base | first 1.0 s excluded | one alert per clip:"]
    for n, r in res["models"].items():
        L.append(f"- {n}: " + "; ".join(f"{t}: {v['base']:.1f} | {v['warm1s']:.1f} | {v['dedup']:.1f}" for t, v in r["artefacts_fa_per_h"].items()))
    L += ["", "| slice | n | verdict | " + " | ".join(f"{n} AUC [CI]" for n in models) + " |", "|" + "---|" * (3 + len(models))]
    for s, r in res["slices"].items():
        L.append(f"| {s} | {r['n']} | {r['verdict']} | " + " | ".join((f"{r['models'][n]['summary']['auc50']:.3f} " + (f(r['models'][n]['auc50_ci']) if r['models'][n]['auc50_ci'] else "")) for n in models) + " |")
    Path(a.out).with_suffix(".md").write_text("\n".join(L)); print("\n".join(L))


def GRID_IDX_MIN(ok): return ok.min()   # lowest threshold index with val FA/h <= target (FA/h falls as thr rises, so this is the most sensitive allowed threshold)


if __name__ == "__main__":
    main()
