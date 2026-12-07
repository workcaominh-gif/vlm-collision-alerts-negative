"""Build arm R samples (jsonl) from the labels we already have. CPU only, DATA or box.
  python build_data.py --split train --out samples_train.jsonl [--culprits culprits.json] [--teacher teacher_clean.jsonl] [--hz-conf 0.5] [--limit N] [--print N]
Sources per clip: vn-finetune manifest (split column = the ONLY split; val/test never go into a train file), hazard_label/out/*.jsonl (hazard_type, hazard_action, confidence, note,
where_if_not_detected), culprits.json (optional; label/merge_labels.py output: culprit class + per-offset box), teacher rationales (optional; teacher.py -> clean).
Field rules: HAZARD = culprit class if a trusted culprit exists else hazard_label type; WHERE = culprit box at the offset (where_from_box) else the hazard_label `where_if_not_detected`
else `unknown`; ACTION = hazard_action; ADVICE: windows ending <= 1.5 s before impact (o >= -12) = brake, the earlier ones = slow (config.ALERT_WINDOW 1.5 s, same as arm D); normals = keep.
REASON priority: teacher (consistency-filtered) > cleaned manifest note > template (counts printed). Offsets (frames at 8 fps before the last frame = impact): -16 -12 -8 -4 for events.
"""
import argparse, json, random
from collections import Counter
from pathlib import Path
import common as K

OFFSETS = (-16, -12, -8, -4)


def load_hazards(d):
    hz = {}
    for f in sorted(Path(d).glob("*.jsonl")):
        for r in K.read_jsonl(f): hz[r["clip"]] = r
    return hz


def load_culprits(path):
    if not path or not Path(path).exists(): return {}
    raw = json.loads(Path(path).read_text())
    return {c: dict(r, objs={int(o): v for o, v in r["objs"].items()}) for c, r in raw.items()}


def culprit_box(rec, o):
    for oo in sorted(rec["objs"], key=lambda q: abs(q - o)):
        if abs(oo - o) > 2: break
        for ob in rec["objs"][oo]:
            if ob["tid"] == rec["culprit"]: return ob["box"]
    return None


def build(man, hz, cul, teach, split, min_conf=0.5, limit=0, normals_per_clip=1, max_normals=0):
    rows, st = [], Counter()
    ms = [m for m in man if m["split"] == split and int(m["usable"])]
    ms.sort(key=lambda m: random.Random(m["clip"]).random())   # deterministic shuffle so --max-normals takes a fixed random subset
    if limit: ms = ms[:limit]
    for m in ms:
        clip, event = m["clip"], m["class"] != "normal"
        if event:
            h = hz.get(clip)
            if h is None or float(h.get("confidence") or 0) < min_conf: st["event_skipped_no_or_low_hazard_label"] += 1; continue
            c = cul.get(clip)
            hazard = K.norm_hazard(c["cls"]) if c else K.norm_hazard(h["hazard_type"])
            if c and K.norm_hazard(h["hazard_type"]) != hazard: st["culprit_vs_hazard_label_conflict"] += 1
            action = h["hazard_action"] if h["hazard_action"] in K.ACTIONS else "other"
            for o in OFFSETS:
                box = culprit_box(c, o) if c else None
                where = K.where_from_box(box) if box else (K.where_from_note(h.get("where_if_not_detected")) or "unknown")
                advice = "brake" if o >= -12 else "slow"
                t = teach.get((clip, o)); note = K.clean_note(m.get("note"))
                reason, src = (t, "teacher") if t else (note, "note") if note else (K.template_reason(hazard, action, advice), "template")
                rows.append(dict(id=f"{clip}@{o}", clip=clip, split=split, source_video=m["source_video"], o=o, ef=None, hazard=hazard, where=where, action=action, reason=reason, advice=advice,
                                 reason_source=src, box=box, hz_conf=h.get("confidence"), cls=m["class"], tod=m.get("time_of_day")))
        else:
            if max_normals and st["normals"] >= max_normals: continue
            st["normals"] += 1
            for k in range(normals_per_clip):
                rr = random.Random(f"{clip}:{k}").random()
                note = K.clean_note(m.get("note")); t = teach.get((clip, None))
                reason, src = (t, "teacher") if t else (note, "note") if note else (K.template_reason("none", "none", "keep"), "template")
                rows.append(dict(id=f"{clip}@n{k}", clip=clip, split=split, source_video=m["source_video"], o=None, ef=round(rr, 4), hazard="none", where="none", action="none", reason=reason, advice="keep",
                                 reason_source=src, box=None, hz_conf=None, cls="normal", tod=m.get("time_of_day")))
    for r in rows:
        r["text"] = K.fmt(r["hazard"], r["where"], r["action"], r["reason"], r["advice"]); assert K.parse(r["text"]) is not None, r["text"]
    return rows, st


def stats(rows, st):
    out = dict(n=len(rows), clips=len({r["clip"] for r in rows}), skipped=dict(st), reason_source=dict(Counter(r["reason_source"] for r in rows)),
               hazard=dict(Counter(r["hazard"] for r in rows)), action=dict(Counter(r["action"] for r in rows)), advice=dict(Counter(r["advice"] for r in rows)),
               where_unknown=sum(r["where"] == "unknown" for r in rows), where_from_culprit_box=sum(r["box"] is not None for r in rows))
    out["reason_text"] = K.distinct_stats([r["reason"] for r in rows])
    out["reason_text_one_per_clip"] = K.distinct_stats(list({r["clip"]: r["reason"] for r in rows}.values()))   # windows of one clip share a note: this is the honest diversity
    for src in ("teacher", "note", "template"):
        out[f"reason_text_{src}"] = K.distinct_stats([r["reason"] for r in rows if r["reason_source"] == src])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val", "test"]); ap.add_argument("--out", required=True)
    ap.add_argument("--vn", default=K.P["vn_root"]); ap.add_argument("--hazard-dir", default=K.P["hazard_dir"]); ap.add_argument("--culprits", default=K.P["culprits"])
    ap.add_argument("--teacher", default=None); ap.add_argument("--hz-conf", type=float, default=0.5); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max-normals", type=int, default=0); ap.add_argument("--print", type=int, default=0, dest="nprint")
    a = ap.parse_args(argv)
    man = K.read_jsonl(Path(a.vn) / "manifest.jsonl")
    teach = {}
    if a.teacher:
        for r in K.read_jsonl(a.teacher):
            assert r["split"] == "train", "teacher text only for train clips"
            if r.get("kept"): teach[(r["clip"], r["o"])] = r["reason"]
    rows, st = build(man, load_hazards(a.hazard_dir), load_culprits(a.culprits), teach, a.split, a.hz_conf, a.limit, 1, a.max_normals)
    if a.split == "train":   # leak guard: no source video of a train row appears in val/test
        bad = {m["source_video"] for m in man if m["split"] in ("val", "test")}
        assert not ({r["source_video"] for r in rows} & bad), "source video shared between train and val/test"
    K.write_jsonl(a.out, rows)
    for r in rows[:a.nprint]: print(r["id"], "|", r["text"])
    print(json.dumps(stats(rows, st), indent=1))


if __name__ == "__main__":
    main()
