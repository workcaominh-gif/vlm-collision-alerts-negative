"""Evaluation of arm D that does not lean on Nexar alone, with every column computable for R3 / A / A+ / VN-fine-tuned from the same score files.
Score file = {clip id: [times, risks]} (vn_finetune.score_clips / vn_test_aplus format). Subcommands:
  students   score VN val + test with the existing students (R3h, R3, A+, A, VN-fine-tuned, original) -> one score file per model per part   [needs timm + modeling_finetune.py]
  armd       score the same clips with a locked arm-D checkpoint (fast path), dump score files + dev table (Nexar val) + latency + text agreement
  report     tables from score files: (a) VN-test event recall at 0.5/1/2 FA/h + lead, per hazard type; (b) continuous-drive replay (alerts/h, bursts);
             (c) long-tail slices with n and a cluster bootstrap CI; (d) rationale agreement (from armd's text_eval.json)
SELECTION vs REPORT: thresholds (FA budgets) are chosen on VN VAL normal driving and applied to VN TEST (flag --thr-from test only for a sanity look; marked); arm-D epoch/variant is
chosen on Nexar val + VN val (arm_d.py), never on VN test; VN test is read once by `report`. The maintainer's standing rule "pick models on VN test recall" would make test optimistic: UNVERIFIED call, see doc.
"""
import argparse, json, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np

import config as C
import data as D

VN_DEFAULT = "./data/vn-finetune"
MODELS = os.environ.get("VLM_MODELS", "./models")
CK = C.FCW / "ckpt_local"
STUDENTS = {   # name -> (loader kind, path)   probe = kdvn_badas ProbeStudent (R3 family), plain = fcw_student.Student (A / A+ / VN-jepa)
    "R3h": ("probe", CK / "AplusVN_probe_r3h.pt"), "R3": ("probe", CK / "AplusVN_probe.pt"), "R3b": ("probe", CK / "AplusVN_probe_r3b.pt"),
    "A+": ("plain", CK / "versionAplus_final.pt"), "A": ("plain", CK / "versionA_final.pt"),
    "VN-finetuned (vn_jepa_prod)": ("plain", Path(MODELS) / "vn_jepa_prod.pt"), "original (student_vits_jepa_prod)": ("plain", Path(MODELS) / "student_vits_jepa_prod.pt"),
}
BUDGETS = (0.5, 1.0, 2.0)
TAIL_SHARE = 0.05      # a category is "tail" if < 5% of TRAIN events (UNVERIFIED threshold)
MIN_N_WEAK, MIN_N_OK = 10, 30


# ----------------------------------------------------------------------------- training / dev data used by arm_d.py

def load_train_dev(S, a, rng):
    """Nexar train (+ VN manifest-train when --vn-cache) -> list of clip dicts with 'hazard' / 'tod_tag'; dev = {'nexar': val clips, 'vn': VN val clips}. Never test."""
    import vn_finetune as V
    tr = S.load_cache(a.clips224, "train"); va_n = S.load_cache(a.clips224, "val"); va_v = []
    if a.limit: tr, va_n = tr[:a.limit], va_n[:a.limit]
    if a.vn_cache:
        man = V.read_manifest(a.vn_manifest)
        clips = V.with_labels(V.attach(S.load_cache(a.vn_cache, "vn"), man), "positive", 0.5)
        by = {m["clip"]: m for m in man}
        for c in clips:
            m = by[c["id"]]; c["hazard"] = m["hit"] or None; tod = m["time_of_day"]
            c["tod_tag"] = "night" if "night" in tod else "rain" if "rain" in tod else None
        tr += [c for c in clips if c["part"] == "train"]
        va_v = [c for c in clips if c["part"] == "val"]
        assert not ({c["source_video"] for c in tr if c.get("vn")} & {c["source_video"] for c in clips if c["part"] in ("val", "test")}), "VN source video shared between train and val/test"
    return tr, dict(nexar=va_n, vn=va_v)


def curve_points(scores, clips, stride=2, warm=0.0, dedup=False, grid=None):
    """Event-recall vs false-alerts-per-hour curve on VN. scores {clip id: (times, risks)}; normal clips give FA/h (alert = rising crossing, first window counts,
    kdvn_badas definition); warm = seconds at the start of every clip whose alerts are NOT counted; dedup = at most one alert per clip.
    Events (crash / near-miss): hit if the risk reaches the threshold at some t <= 0. -> dict(thr, fa_per_h, recall, hours)."""
    if grid is None:
        grid = np.unique(np.r_[np.linspace(0.02, 0.98, 97), np.linspace(0.98, 0.9999, 40)])
    nor = [c for c in clips if c["cls"] == "normal" and c["id"] in scores]
    ev = [c for c in clips if c["cls"] != "normal" and c["id"] in scores]
    hours = sum(len(scores[c["id"]][1]) for c in nor) * stride / 8 / 3600
    nr = [(np.asarray(scores[c["id"]][1]), np.asarray(scores[c["id"]][0])) for c in nor]
    maxr = np.array([(lambda t, r: r[t <= 0].max() if (t <= 0).any() else -1.0)(np.asarray(scores[c["id"]][0]), np.asarray(scores[c["id"]][1])) for c in ev])
    fa, rec = [], []
    for thr in grid:
        n = 0
        for r, t in nr:
            ab = r >= thr
            rise = np.r_[ab[:1], ab[1:] & ~ab[:-1]] if len(ab) else ab
            if warm > 0 and len(t): rise = rise & (t >= t[0] + warm)
            k = int(rise.sum())
            n += min(k, 1) if dedup else k
        fa.append(n / max(hours, 1e-9)); rec.append(float((maxr >= thr).mean()) if len(maxr) else 0.0)
    return dict(thr=np.asarray(grid), fa_per_h=np.asarray(fa), recall=np.asarray(rec), hours=hours, n_events=len(ev))


def curve_summary(pts, top=50.0):
    """recall at 10 / 25 / 50 FA/h (best recall among thresholds with FA/h <= budget) and the normalised area under the recall-vs-FA/h curve from 0 to `top` (mean over a 0..top grid)."""
    fa, rec = pts["fa_per_h"], pts["recall"]
    def at(b):
        ok = fa <= b
        return float(rec[ok].max()) if ok.any() else 0.0
    bud = np.linspace(0, top, 101)
    return dict(auc50=float(np.mean([at(b) for b in bud])), rec10=at(10.0), rec25=at(25.0), rec50=at(50.0))


def select_scores(model, S, va, dev):
    """{variant: selection score on DEV}: mean of Nexar-val mAP (0.5/1/1.5 s) and the VN-val normalised area under the recall-vs-FA/h curve (0-50 FA/h) when VN val exists
    (changed 2026-12-02 from recall at 1 FA/h, which is 0 for every model on this data)."""
    import arm_d as AD
    res = {}
    raw_n = AD.raw_scores(model, S, va["nexar"], dev, stride_normal=1)
    raw_v = AD.raw_scores(model, S, va["vn"], dev) if va["vn"] else None
    for v in C.SCORES:
        with D.scoring_as_student(AD.to_frame_scores(raw_n, va["nexar"], v)) as S2:
            s = S2.validate(None, va["nexar"], dev)["mAP_nexar"]
        if raw_v is not None:
            sc = AD.to_vn_scores(raw_v, va["vn"], v)
            s = 0.5 * (s + curve_summary(curve_points(sc, va["vn"]))["auc50"])
        res[v] = float(s)
    return res


# ----------------------------------------------------------------------------- operating points and per-event hits

def fa_thresholds(scores, clips, budgets=BUDGETS, stride=2):
    """thresholds so that alerts/h on the normal clips of `clips` <= budget (kdvn_badas.fa_threshold_table: alert = rising crossing). -> ({budget: thr}, hours)"""
    import kdvn_badas as K
    vcl = [dict(id=c["id"], cls=c["cls"]) for c in clips]
    thr, hours = K.fa_threshold_table(scores, vcl, budgets, stride)
    return thr, hours


def recall_hits(scores, events, thr):
    """per event: hit (risk >= thr at some t <= 0, i.e. alert before the impact) and lead s (first such crossing). -> (hit bool [n], lead [n] nan if miss)"""
    hit, lead = np.zeros(len(events), bool), np.full(len(events), np.nan)
    for i, c in enumerate(events):
        t, r = (np.asarray(v) for v in scores[c["id"]])
        k = np.nonzero((r >= thr) & (t <= 0))[0]
        if len(k): hit[i], lead[i] = True, -t[k[0]]
    return hit, lead


def boot_ci(hit, groups, B=2000, seed=0):
    """cluster bootstrap (resample source videos) of the mean hit rate -> (lo, hi)."""
    rng = np.random.default_rng(seed); g = np.asarray(groups); u = np.unique(g)
    idx = [np.nonzero(g == x)[0] for x in u]
    vals = [hit[np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])].mean() for _ in range(B)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_diff_ci(h_a, h_b, groups, B=2000, seed=0):
    """cluster-bootstrap CI of mean(h_a) - mean(h_b) on the SAME events."""
    rng = np.random.default_rng(seed); g = np.asarray(groups); u = np.unique(g); idx = [np.nonzero(g == x)[0] for x in u]; d = h_a.astype(float) - h_b.astype(float)
    vals = [d[np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])].mean() for _ in range(B)]
    return float(d.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def verdict(n):
    return "NO CONCLUSION (n<%d)" % MIN_N_WEAK if n < MIN_N_WEAK else ("weak (n<%d)" % MIN_N_OK if n < MIN_N_OK else "ok")


# ----------------------------------------------------------------------------- slices from EXISTING labels only

def tail_categories(manifest, hazards=None):
    """categories (hit type, time-of-day tags, hazard action) with < TAIL_SHARE of TRAIN events, ranked by frequency. -> (counts Counter, tail set)"""
    cnt, n = Counter(), 0
    for m in manifest:
        if m["split"] != "train" or not int(m["usable"]) or m["class"] == "normal": continue
        n += 1
        for k in categories(m, hazards): cnt[k] += 1
    return cnt, {k for k, v in cnt.items() if v / max(n, 1) < TAIL_SHARE}, n


def categories(m, hazards=None):
    out = []
    h = (hazards or {}).get(m["clip"], {})
    ht = h.get("hazard_type") or m.get("hit")
    if ht: out.append("hazard:" + {"motorcycle": "motorbike", "person": "pedestrian"}.get(ht, ht))
    tod = m.get("time_of_day") or ""
    for t in ("night", "rain", "dusk"):
        if t in tod: out.append("tod:" + t)
    if h.get("hazard_action"): out.append("action:" + h["hazard_action"])
    return out


def build_slices(test_events, manifest, hazards=None, reference_hit=None):
    """{slice name: index array into test_events}. Slices: every category present, pooled TAIL (union of tail categories by TRAIN frequency), HEAD (the rest);
    plus 'hard_for_R3' (R3-selected, biased against R3, report separately) when reference_hit is given."""
    by = {m["clip"]: m for m in manifest}
    cnt, tail, ntr = tail_categories(manifest, hazards)
    cats = [categories(by[c["id"]], hazards) for c in test_events]
    tail = set(tail) | {k for cs in cats for k in cs if cnt.get(k, 0) / max(ntr, 1) < TAIL_SHARE}   # categories unseen in train are the rarest of all
    sl = {}
    for k in sorted({k for cs in cats for k in cs}):
        sl[k] = np.array([i for i, cs in enumerate(cats) if k in cs], int)
    is_tail = np.array([any(k in tail for k in cs) for cs in cats])
    sl["POOLED_TAIL"], sl["HEAD (not tail)"] = np.nonzero(is_tail)[0], np.nonzero(~is_tail)[0]
    sl["ALL events"] = np.arange(len(test_events))
    if reference_hit is not None: sl["hard_for_R3 (R3-selected: biased vs R3, NOT a headline)"] = np.nonzero(~reference_hit)[0]
    return sl, dict(train_event_counts=dict(cnt.most_common()), tail_categories=sorted(tail), train_events=ntr, tail_share_rule=TAIL_SHARE)


def pass_condition(groups_all, hits, sl, arm="armD", students=None):
    """PROPOSAL: arm D >= every student on pooled-tail recall at 1 FA/h with the paired CI excluding a tie (lo > 0 vs the best student), and not worse on HEAD beyond noise (paired CI lo > -0.05)."""
    students = students or [n for n in hits if n != arm]
    idx_t, idx_h = sl["POOLED_TAIL"], sl["HEAD (not tail)"]
    out = dict(proposal=True)
    if arm not in hits or not len(idx_t): return dict(out, evaluable=False)
    best = max(students, key=lambda s: hits[s][1.0][0][idx_t].mean())
    groups = np.asarray(groups_all)
    d_t = paired_diff_ci(hits[arm][1.0][0][idx_t], hits[best][1.0][0][idx_t], groups[idx_t])
    d_h = paired_diff_ci(hits[arm][1.0][0][idx_h], hits[best][1.0][0][idx_h], groups[idx_h]) if len(idx_h) else None
    return dict(out, evaluable=True, best_student_on_tail=best, tail_n=int(len(idx_t)), tail_diff_mean_lo_hi=d_t, head_diff_mean_lo_hi=d_h,
                tail_beats_every_student_and_excludes_tie=bool(d_t[1] > 0 and all(hits[arm][1.0][0][idx_t].mean() >= hits[s][1.0][0][idx_t].mean() for s in students)),
                head_not_worse_beyond_noise=bool(d_h is None or d_h[1] > -0.05), n_verdict=verdict(len(idx_t)))


# ----------------------------------------------------------------------------- continuous-drive replay + rationale agreement

def replay_stats(scores, clips, thr, stride=2, fps=8):
    """Alerts per hour and burst statistics on continuous normal driving. Alert = rising crossing of thr; burst = a run of consecutive windows at or above thr (seconds);
    gaps = seconds between consecutive alert onsets within a clip. `clips` = normal clips (or long drives) whose scores are in `scores`."""
    n_al, secs, runs, gaps, above = 0, 0.0, [], [], 0
    for c in clips:
        r = np.asarray(scores[c["id"]][1]); ab = r >= thr; dt = stride / fps
        secs += len(r) * dt; above += int(ab.sum())
        on = np.nonzero(ab & ~np.r_[False, ab[:-1]])[0]; n_al += len(on)
        gaps += list(np.diff(on) * dt)
        i = 0
        while i < len(ab):
            if ab[i]:
                j = i
                while j < len(ab) and ab[j]: j += 1
                runs.append((j - i) * dt); i = j
            else: i += 1
    h = secs / 3600
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else None   # noqa: E731
    return dict(hours=round(h, 4), alerts=n_al, alerts_per_hour=round(n_al / h, 2) if h else None, share_time_above=round(above / max(secs * fps / stride, 1), 5),
                burst_s=dict(n=len(runs), median=q(runs, 50), p90=q(runs, 90), max=float(max(runs)) if runs else None), gap_between_alerts_s=dict(n=len(gaps), median=q(gaps, 50), p10=q(gaps, 10)))


def agreement(records):
    """records: [{head: class idx (argmax of head at that tick), text: parsed decision string or None, label: class idx}] -> decision-token agreement with the head and with the label."""
    names = C.CLASSES; ok = [r for r in records if r["text"] in names]
    f = lambda xs: float(np.mean(xs)) if xs else None   # noqa: E731
    return dict(n=len(records), parsed=len(ok), parse_rate=len(ok) / max(len(records), 1),
                agree_head=f([names[r["head"]] == r["text"] for r in ok]), agree_label=f([names[r["label"]] == r["text"] for r in ok]),
                agree_head_alert_only=f([r["text"] == "ALERT" for r in ok if r["head"] == C.ALERT]),
                head_vs_label=f([r["head"] == r["label"] for r in records]))


def run_text_eval(model, S, clips, dev, stride=8, limit=200):
    """Generate the rationale on demand at sampled ticks and compare decision token vs head vs label."""
    import torch, arm_d as AD
    recs = []; model.eval()
    for c in clips:
        y = D.frame_labels(c)
        for e in range(S.FRAMES - 1, c["frames"], stride):
            if y[e] < 0 or len(recs) >= limit: continue
            x = AD.window_batch(S, [(c, e)], dev)
            with torch.no_grad(): lg, _ = model.fast(x)
            txt, dec = model.generate(x)
            recs.append(dict(head=int(lg.argmax(-1)), text=dec[0], label=int(y[e]), sample=txt[0]))
    return recs


# ----------------------------------------------------------------------------- dev table (Nexar val): same columns as RESULTS_TABLE.md

def dev_table(raw, clips, dev, variant):
    import arm_d as AD, evaluate as E
    pf = AD.to_frame_scores(raw, clips, variant)
    with D.scoring_as_student(pf) as S2:
        res = S2.validate(None, clips, dev)
    res["recall_at_fa_per_h"] = E.recall_table(pf, clips)
    full = {c["array"]: (_full(raw[c["array"]], c, 1), None) for c in clips}
    res["three_class"] = E.three_class(full, clips)
    return res


def _full(r, c, d):
    e, lg, rk = r; out = np.zeros((c["frames"], 3)); out[e] = lg; return out


# ----------------------------------------------------------------------------- CLI

def load_scores(p):
    return {k: tuple(v) for k, v in json.loads(Path(p).read_text()).items()} if p and Path(p).exists() else None


def vn_clips(S, vn_dir, cache, part):
    import vn_finetune as V
    man = [m for m in V.read_manifest(vn_dir) if m["split"] == part]
    S.build_cache(V.vn_rows(vn_dir, man, S.T_TRAIN), cache, workers=4)
    cl = V.with_labels(V.attach(S.load_cache(cache, "vn"), man), "positive", 0.5)
    return [c for c in cl if c["part"] == part], man


def cmd_students(a):
    import torch, vn_finetune as V
    sys.path.insert(0, a.code_dir)
    S = C.student(); dev = torch.device(a.device); Path(a.scores).mkdir(parents=True, exist_ok=True)
    for part in ("val", "test"):
        clips, _ = vn_clips(S, a.vn, f"{a.cache}_{part}", part)
        for name, (kind, path) in STUDENTS.items():
            f = Path(a.scores) / f"{name.split(' ')[0].replace('+', 'plus')}_{part}.json"
            if f.exists() or not Path(path).exists():
                print("skip" if f.exists() else "MISSING", name, path); continue
            if kind == "probe":
                import kdvn_badas as K
                m = K.make_model(None, dev, code_dir=a.code_dir); m.load_state_dict(torch.load(path, map_location="cpu"), strict=False); m.net.with_cp = False
            else:
                m = S.Student(None, code_dir=a.code_dir); m.load_state_dict(torch.load(path, map_location="cpu"))
            f.write_text(json.dumps(V.score_clips(S, m.to(dev).eval(), clips, dev))); print("scored", name, part, flush=True)


def cmd_report(a):
    man = [json.loads(l) for l in (Path(a.vn) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    hz = {}
    for f in Path(a.hazard_dir).glob("*.jsonl"):
        for l in f.read_text().splitlines():
            if l.strip(): r = json.loads(l); hz[r["clip"]] = r
    by = {m["clip"]: m for m in man}
    test = [m for m in man if m["split"] == "test" and int(m["usable"]) and not int(m.get("foreign") or 0) and (m["class"] == "normal" or m["confidence"] in ("", None) or float(m["confidence"]) >= 0.5)]
    mk = lambda m: dict(id=m["clip"], cls=m["class"], source_video=m["source_video"], source_kind=m["source_kind"])   # noqa: E731
    test_all = [mk(m) for m in test]; events = [c for c in test_all if c["cls"] != "normal"]; normals = [c for c in test_all if c["cls"] == "normal"]
    val_all = [mk(m) for m in man if m["split"] == "val" and int(m["usable"])]
    models = {}
    for spec in a.scores:
        name, paths = spec.split("=", 1); tp, _, vp = paths.partition(",")
        models[name] = (load_scores(vp), load_scores(tp))
    out = dict(selection="thresholds from VN val normals" if a.thr_from == "val" else "thresholds from VN TEST normals (sanity look only, optimistic)", n_test_events=len(events), n_test_normals=len(normals))
    # thresholds + slices
    thr, tabs = {}, {}
    for n, (vs, ts) in models.items():
        thr[n] = fa_thresholds(vs, val_all)[0] if (a.thr_from == "val" and vs) else fa_thresholds(ts, test_all)[0]
    hits = {n: {b: recall_hits(ts, events, thr[n][b]) for b in BUDGETS} for n, (vs, ts) in models.items()}
    ref = a.reference if a.reference in hits else None
    sl, meta = build_slices(events, man, hz, hits[ref][1.0][0] if ref else None)
    groups = np.array([c["source_video"] for c in events]); slices = {}
    for s, idx in sl.items():
        row = dict(n=int(len(idx)), verdict=verdict(len(idx)), models={})
        for n in models:
            row["models"][n] = {str(b): dict(recall=(float(hits[n][b][0][idx].mean()) if len(idx) else None), ci=(boot_ci(hits[n][b][0][idx], groups[idx]) if len(idx) > 1 else None),
                                              lead_median_s=(float(np.nanmedian(hits[n][b][1][idx])) if len(idx) and np.isfinite(hits[n][b][1][idx]).any() else None)) for b in BUDGETS}
        slices[s] = row
    out.update(meta=meta, thresholds={n: {str(b): v for b, v in thr[n].items()} for n in models}, slices=slices)
    # per-hazard-type VN test recall table is the 'hazard:*' slices above; replay:
    out["replay_normal_driving"] = {n: {str(b): {kind: replay_stats(ts, [c for c in normals if kind == "all" or c["source_kind"] == kind], thr[n][b]) for kind in ("all", "drive")} for b in BUDGETS} for n, (vs, ts) in models.items()}
    for spec in a.drive_scores or []:   # long continuous drives (same score-file format, clip ids = drive ids)
        name, p = spec.split("=", 1); ds = load_scores(p)
        out.setdefault("replay_long_drives", {})[name] = {str(b): replay_stats(ds, [dict(id=k) for k in ds], thr[name][b]) for b in BUDGETS} if name in thr else "no threshold for that model"
    arm = a.arm if a.arm in models else None
    if arm and len(models) > 1:
        out["pass_condition_PROPOSAL"] = pass_condition(groups, hits, sl, arm)
    if a.text_eval and Path(a.text_eval).exists(): out["rationale_agreement"] = agreement(json.loads(Path(a.text_eval).read_text()))
    Path(a.out).write_text(json.dumps(out, indent=1)); print(render(out))


def render(out):
    L = [f"selection: {out['selection']} | test events {out['n_test_events']}, normals {out['n_test_normals']}", f"tail categories (<{TAIL_SHARE:.0%} of train events): {out['meta']['tail_categories']}", ""]
    names = list(out["thresholds"])
    L.append("| slice | n | verdict | " + " | ".join(f"{n} @1FA/h [CI]" for n in names) + " |"); L.append("|" + "---|" * (3 + len(names)))
    for s, r in out["slices"].items():
        cell = lambda m: ("-" if m["1.0"]["recall"] is None else f"{m['1.0']['recall']:.2f} [{m['1.0']['ci'][0]:.2f},{m['1.0']['ci'][1]:.2f}]" if m["1.0"]["ci"] else f"{m['1.0']['recall']:.2f}")   # noqa: E731
        L.append(f"| {s} | {r['n']} | {r['verdict']} | " + " | ".join(cell(r["models"][n]) for n in names) + " |")
    if "pass_condition_PROPOSAL" in out: L += ["", "pass condition (proposal): " + json.dumps(out["pass_condition_PROPOSAL"])]
    return "\n".join(L)


def cmd_armd(a):
    import torch, arm_d as AD
    S = C.student(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu"); assert ck.get("locked"), "unlocked checkpoint"
    ns = argparse.Namespace(**ck["args"]); ns.r3_ckpt = a.r3_ckpt or ns.r3_ckpt; ns.code_dir = a.code_dir
    model = AD.build_real(ns, dev); model.load_state_dict(ck["state"], strict=False); model.set_stage(2 if ns.stage == 2 else 1)
    ok, h = model.check_trunk(); assert ok in (True, None) and (ck["trunk_hash"] == h or ns.trunk_k > 0), "trunk hash differs from the checkpoint's"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); v = ck["variant"]
    for part in ("val", "test"):
        clips, _ = vn_clips(S, a.vn, f"{a.cache}_{part}", part)
        raw = AD.raw_scores(model, S, clips, dev)
        (out / f"armD_{part}.json").write_text(json.dumps(AD.to_vn_scores(raw, clips, v)))
    nexar = S.load_cache(a.clips224, "val"); raw = AD.raw_scores(model, S, nexar, dev, stride_normal=1)
    res = dict(variant=v, dev_nexar=dev_table(raw, nexar, dev, v))
    x = AD.window_batch(S, [(nexar[0], S.FRAMES - 1)] * 8, dev)
    res["latency_ms_batch8"] = model.timed(x); res["trunk_hash_ok"] = ok
    recs = run_text_eval(model, S, nexar, dev); (out / "text_eval.json").write_text(json.dumps(recs)); res["rationale_agreement_nexar_dev"] = agreement(recs)
    (out / "armD_dev.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("students", "armd", "report"):
        p = sub.add_parser(n); p.add_argument("--vn", default=VN_DEFAULT); p.add_argument("--code-dir", default="./work/code"); p.add_argument("--cache", default="./work/vn224")
        p.add_argument("--hazard-dir", default=str(C.FCW.parent / "results/fcw/hazard_label/out"))
    s = sub.choices["students"]; s.add_argument("--scores", required=True); s.add_argument("--device", default="cuda")
    s = sub.choices["armd"]; s.add_argument("--ckpt", required=True); s.add_argument("--r3-ckpt"); s.add_argument("--out", required=True); s.add_argument("--clips224", default=C.CLIPS224)
    s = sub.choices["report"]; s.add_argument("--scores", nargs="+", required=True, help="NAME=test.json[,val.json]"); s.add_argument("--drive-scores", nargs="*")
    s.add_argument("--reference", default="R3h"); s.add_argument("--arm", default="armD"); s.add_argument("--thr-from", default="val", choices=["val", "test"]); s.add_argument("--text-eval"); s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"students": cmd_students, "armd": cmd_armd, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
