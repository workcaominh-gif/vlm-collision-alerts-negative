"""Rationale targets for arm D (no maintainer labelling, no paid APIs). Cache = jsonl, one row per (clip, tick):
  {"stem": clips224 file stem, "e": window end frame, "label": 0/1/2 (SILENT/OBSERVE/ALERT, data.frame_labels), "text": <= 20 words, "decision": teacher's own decision or null,
   "hazard": car|truck|motorbike|bus|bicycle|pedestrian|animal|other|null, "source": teacher|template|vn_note, "kept": true/false}
Steps (TRAIN clips only; val/test/holdout never enter, asserted):
  1. teacher   (GPU box)  Qwen2.5-VL-7B-Instruct, 8 frames per window, BLIND to the label: actors, relative motion, why risk rises or not, decision.  -> teacher_raw.jsonl
  2. filter    (CPU)      keep the teacher text only if its decision equals the label of that window; otherwise a label-built template sentence; keep rates printed.
  3. vn_notes  (CPU)      VN train clips: the agent-written manifest `note` + `hit` + time_of_day (+ hazard_type/action from eval/results/fcw/hazard_label/out) as rationale.
  python rationales.py teacher --clips224 DIR --parts train --out teacher_raw.jsonl --stride 8 [--limit N]
  python rationales.py filter  --raw teacher_raw.jsonl --clips224 DIR --out rationales_nexar.jsonl
  python rationales.py vn_notes --vn /Volumes/.../vn-finetune --hazard-dir eval/results/fcw/hazard_label/out --out rationales_vn.jsonl
The teacher section was NOT run (no GPU, no downloads on the Mac); transformers class names/arguments for Qwen2.5-VL are from memory (UNVERIFIED) - `teacher --probe` runs 2 windows first.
"""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

import config as C
import data as D

TEACHER = "Qwen/Qwen2.5-VL-7B-Instruct"   # V (HF API 2026-12-02): apache-2.0, ungated, 8.29B bf16 ~16.6 GB. Alternative Qwen/Qwen3-VL-8B-Instruct (apache-2.0, 8.77B): --teacher-model
TEACHER_PROMPT = ("These 8 frames are consecutive moments (about 2 seconds) from a car dashcam; the camera car is ours. Answer in exactly 4 lines, filling in each line with what you see "
                  "(do not repeat these instructions):\n"
                  "ACTORS: one or two words from [car, truck, motorbike, bus, bicycle, pedestrian, animal, other] for the road user that matters most\n"
                  "MOTION: how that road user moves relative to our car\n"
                  "DECISION: one word, ALERT if a collision with our car is about to happen, OBSERVE if a risk may be building, SILENT if the road is calm\n"
                  "RATIONALE: at most 20 words saying what is happening and why the risk rises or not\n"
                  "Example of the format (content is only an illustration):\n"
                  "ACTORS: bus\nMOTION: pulling out from the right\nDECISION: OBSERVE\nRATIONALE: a bus is pulling out ahead and may cross our lane")
HAZARDS = ("car", "truck", "motorbike", "bus", "bicycle", "pedestrian", "animal", "other")
SYN = {"motorcycle": "motorbike", "scooter": "motorbike", "moped": "motorbike", "bike": "bicycle", "cyclist": "bicycle", "person": "pedestrian", "people": "pedestrian",
       "child": "pedestrian", "dog": "animal", "cow": "animal", "buffalo": "animal", "van": "car", "suv": "car", "sedan": "car", "lorry": "truck", "container": "truck"}
TEMPLATE = {C.SILENT: "the road ahead is calm, no road user is moving toward our path",
            C.OBSERVE: "a {h} nearby may move into our path, risk could rise",
            C.ALERT: "a {h} is on a collision course with our car, braking needed now"}


def hazard_of(text):
    t = (text or "").lower()
    for w in re.findall(r"[a-z]+", t):
        w = SYN.get(w, w)
        if w in HAZARDS: return w
    return None


def clip_words(s, n=20):
    return " ".join(s.replace("\n", " ").split()[:n]).strip(" .;,")


def template(label, hazard):
    return TEMPLATE[label].format(h=hazard or "road user")


def ticks(c, stride):
    """tick ends inside the supervised range of clip dict c (frames, times, label, alert) every `stride` frames, with the label of that tick."""
    y = D.frame_labels(c)
    return [(e, int(y[e])) for e in range(0, c["frames"], stride) if y[e] >= 0]


# ----------------------------------------------------------------------------- 1. teacher (GPU)

def parse_teacher(raw):
    g = {k: "" for k in ("ACTORS", "MOTION", "DECISION", "RATIONALE")}
    for line in raw.splitlines():
        m = re.match(r"\s*(ACTORS|MOTION|DECISION|RATIONALE)\s*:\s*(.*)", line, re.I)
        if m: g[m.group(1).upper()] = m.group(2).strip()
    d = re.search(r"(ALERT|OBSERVE|SILENT)", g["DECISION"].upper())
    return dict(actors=g["ACTORS"], motion=g["MOTION"], decision=d.group(1) if d else None, text=clip_words(g["RATIONALE"]), hazard=hazard_of(g["ACTORS"]))


def run_teacher(a):
    """Batched (a.batch windows per generate call, left padding), resumable, stops after a.max_minutes. Crash clips use --stride, normal clips --stride-normal."""
    import time
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration   # names verified on the box (transformers 5.25)
    assert set(a.parts.split(",")) <= {"train"}, "teacher runs on TRAIN clips only"
    S = C.student()
    proc = AutoProcessor.from_pretrained(a.teacher_model, min_pixels=224 * 224, max_pixels=336 * 336)
    proc.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.teacher_model, dtype=torch.bfloat16, device_map="cuda").eval()
    done = set()
    out = Path(a.out)
    if out.exists(): done = {(r["stem"], r["e"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    n, t0, jobs = 0, time.time(), []

    def flush(f):
        nonlocal n, jobs
        if not jobs: return
        txts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": TEACHER_PROMPT}]}], add_generation_prompt=True) for _, _, _, imgs in jobs]
        inp = proc(text=txts, images=[im for *_, imgs in jobs for im in imgs], padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=100, do_sample=False)
        raws = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for (stem, e, lab, _), raw in zip(jobs, raws):
            f.write(json.dumps(dict(stem=stem, e=e, label=lab, raw=raw)) + "\n"); n += 1
        f.flush(); jobs = []
        print(f"windows {n}  {n / (time.time() - t0):.2f}/s  {(time.time() - t0) / 60:.1f} min", flush=True)

    with out.open("a") as f:
        for part in a.parts.split(","):
            clips = S.load_cache(a.clips224, part)[: a.limit or None]
            for c in clips:
                arr = np.load(c["array"], mmap_mode="r"); stem = Path(c["array"]).stem
                for e, lab in ticks(c, a.stride if c["label"] == 1 else a.stride_normal):
                    if e < S.FRAMES - 1 or (stem, e) in done: continue
                    idx = [max(0, e - 15 + 2 * j) for j in range(8)]   # 8 of the 16 window frames (every 2nd = 4 fps)
                    jobs.append((stem, e, lab, [Image.fromarray(np.asarray(arr[i])) for i in idx]))
                    if len(jobs) >= a.batch: flush(f)
                    if a.probe and n >= 2: return
                    if (time.time() - t0) / 60 > a.max_minutes: flush(f); print("time budget reached", flush=True); return
        flush(f)


# ----------------------------------------------------------------------------- 2. consistency filter (CPU)

def filter_rows(raw_rows, parts_ok=("train",)):
    """-> (rationale rows, stats). Keep teacher text iff teacher decision == label of the window and text is non-empty; else a template from the label."""
    rows, st = [], Counter()
    for r in raw_rows:
        assert r["stem"].split("_")[0] in parts_ok, f"non-train stem {r['stem']}"
        t = parse_teacher(r["raw"]); lab = r["label"]
        agree = t["decision"] == C.CLASSES[lab] and len(t["text"].split()) >= 3
        st[(C.CLASSES[lab], "kept" if agree else "template")] += 1
        rows.append(dict(stem=r["stem"], e=r["e"], label=lab, text=t["text"] if agree else template(lab, t["hazard"]), decision=t["decision"], hazard=t["hazard"],
                         source="teacher" if agree else "template", kept=bool(agree)))
    rates = {c: round(st[(c, "kept")] / max(st[(c, "kept")] + st[(c, "template")], 1), 3) for c in C.CLASSES}
    rates["n"] = len(rows); rates["overall"] = round(sum(r["kept"] for r in rows) / max(len(rows), 1), 3)
    return rows, rates


# ----------------------------------------------------------------------------- 3. VN notes (CPU, DATA)

def vn_rows(manifest, hazards, holdout_sources=(), min_conf=0.5, stride=4):
    """Rationales from the agent-written manifest fields for manifest split == 'train' ONLY. Asserts that no val/test/holdout source video or clip id enters."""
    bad_src = {m["source_video"] for m in manifest if m["split"] in ("val", "test")} | set(holdout_sources)
    rows = []
    for m in manifest:
        if m["split"] != "train" or not int(m["usable"]): continue
        event = m["class"] != "normal"
        if event and m["confidence"] not in ("", None) and float(m["confidence"]) < min_conf: continue
        assert m["source_video"] not in bad_src and m["split"] == "train", f"leak {m['clip']}"
        n = 40 if event else 80
        c = dict(frames=n, times=[(i - (n - 1)) / 8 for i in range(n)], label=int(event), alert=None)
        hz = hazards.get(m["clip"], {})
        h = hazard_of(hz.get("hazard_type") or m.get("hit")) if event else None
        tod = (m.get("time_of_day") or "").replace("|", " and ")
        note = clip_words(m.get("note") or "")
        for e, lab in ticks(c, stride):
            if e < 15: continue
            base = note if lab != C.SILENT or not event else template(C.SILENT, h)
            text = clip_words(f"{tod}: {base}" if tod and tod != "day" else base)
            rows.append(dict(stem=f"vn_{m['clip']}_0", e=e, label=lab, text=text, decision=None, hazard=h, tod_tag=("night" if "night" in tod else "rain" if "rain" in tod else None),
                             action=hz.get("hazard_action"), source="vn_note", kept=True, clip=m["clip"]))
    ids = {r["clip"] for r in rows}
    assert not ids & {m["clip"] for m in manifest if m["split"] in ("val", "test")}, "VN val/test id in rationales"
    return rows


# ----------------------------------------------------------------------------- 1b. LABEL-CONDITIONED teacher (D2): crash clips only, train only. POST-HOC: the teacher is told the outcome.
LC_PROMPT = {2: "a collision between our car and another road user happens within about 1.5 seconds after the LAST frame",
             1: "a collision or near-miss between our car and another road user happens about 2 to 4 seconds after the LAST frame"}
LC_TEMPLATE = ("These 16 frames are consecutive moments (about 2 seconds) from a car dashcam; the camera car is ours. In this video, {fact}. "
               "Looking only at what is visible in the frames, answer in exactly 3 lines, filling in each line (do not repeat these instructions, and never mention that you were told anything):\n"
               "ACTORS: one or two words from [car, truck, motorbike, bus, bicycle, pedestrian, animal, other] for the OTHER road user involved\n"
               "MOTION: what that road user is doing (e.g. turning, braking, crossing, merging, stopping)\n"
               "RATIONALE: at most 20 words saying who the other road user is and what motion creates the danger\n"
               "Example of the format (content is only an illustration):\n"
               "ACTORS: bus\nMOTION: pulling out from the right\nRATIONALE: a bus is pulling out from the right into our lane")
MOTION_WORDS = ("turn", "brak", "cross", "merg", "stop", "cut", "swerv", "pull", "revers", "slow", "approach", "chang", "mov", "driv", "enter", "overtak", "pass", "decelerat", "halt", "veer", "dart", "run", "walk", "ahead", "swing", "block")
TOLD = re.compile(r"\b(told|instruct|provided|prompt|you said|as stated|ground truth|given that|we are told|the question)\b", re.I)


def parse_lc(raw, label):
    g = {k: "" for k in ("ACTORS", "MOTION", "RATIONALE")}
    for line in raw.splitlines():
        m = re.match(r"\s*(ACTORS|MOTION|RATIONALE)\s*:\s*(.*)", line, re.I)
        if m: g[m.group(1).upper()] = m.group(2).strip()
    text = clip_words(g["RATIONALE"])
    hz = hazard_of(g["ACTORS"]) or hazard_of(text)
    motion = any(w in (g["MOTION"] + " " + text).lower() for w in MOTION_WORDS) and len(g["MOTION"].split()) >= 1
    ok = bool(hz) and motion and len(text.split()) >= 5 and not TOLD.search(raw) and "instruction" not in raw.lower()
    return dict(text=text, hazard=hz, kept=ok)


def run_teacher_lc(a):
    import time
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    S = C.student()
    proc = AutoProcessor.from_pretrained(a.teacher_model, min_pixels=224 * 224, max_pixels=336 * 336)
    proc.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.teacher_model, dtype=torch.bfloat16, device_map="cuda").eval()
    out = Path(a.out); done = set()
    if out.exists(): done = {(r["stem"], r["e"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    n, t0, jobs = 0, time.time(), []

    def flush(f):
        nonlocal n, jobs
        if not jobs: return
        txts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": LC_TEMPLATE.format(fact=LC_PROMPT[lab])}]}], add_generation_prompt=True) for _, _, lab, imgs in jobs]
        inp = proc(text=txts, images=[im for *_, imgs in jobs for im in imgs], padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=90, do_sample=False)
        raws = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for (stem, e, lab, _), raw in zip(jobs, raws):
            f.write(json.dumps(dict(stem=stem, e=e, label=lab, raw=raw)) + "\n"); n += 1
        f.flush(); jobs = []
        print(f"windows {n}  {n / (time.time() - t0):.2f}/s  {(time.time() - t0) / 60:.1f} min", flush=True)

    with out.open("a") as f:
        for c in S.load_cache(a.clips224, "train")[: a.limit or None]:
            if c["label"] != 1: continue
            arr = np.load(c["array"], mmap_mode="r"); stem = Path(c["array"]).stem
            for e, lab in ticks(c, a.stride):
                if lab not in (1, 2) or e < S.FRAMES - 1 or (stem, e) in done: continue
                jobs.append((stem, e, lab, [Image.fromarray(np.asarray(arr[max(0, e - 15 + j)])) for j in range(16)]))
                if len(jobs) >= a.batch: flush(f)
                if (time.time() - t0) / 60 > a.max_minutes: flush(f); print("time budget reached", flush=True); return
        flush(f)


def build_lc(a):
    """teacher_lc raw -> rationale rows (source teacher_lc) + merged file = rat.jsonl with ALERT/OBSERVE template rows replaced where an lc row is within 4 frames."""
    rows = []
    for r in map(json.loads, Path(a.raw).read_text().splitlines()):
        q = parse_lc(r["raw"], r["label"])
        rows.append(dict(stem=r["stem"], e=r["e"], label=r["label"], text=q["text"], decision=C.CLASSES[r["label"]], hazard=q["hazard"], source="teacher_lc", kept=q["kept"]))
    kept = [r for r in rows if r["kept"]]
    rate = {C.CLASSES[l]: round(sum(r["kept"] for r in rows if r["label"] == l) / max(1, sum(r["label"] == l for r in rows)), 3) for l in (1, 2)}
    print(json.dumps(dict(n=len(rows), kept=len(kept), keep_rate=rate)))
    base = [json.loads(l) for l in Path(a.base).read_text().splitlines() if l.strip()]
    by = {}
    for r in kept: by.setdefault((r["stem"], r["label"]), []).append(r["e"])
    out = [b for b in base if not (b["source"] == "template" and any(abs(e - b["e"]) <= 4 for e in by.get((b["stem"], b["label"]), [])))] + kept
    Path(a.out).write_text("\n".join(json.dumps(r) for r in out) + "\n")
    print("merged rows", len(out), "dropped templates", len(base) + len(kept) - len(out))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher", "filter", "vn_notes", "teacher_lc", "build_lc"]); ap.add_argument("--base")
    ap.add_argument("--clips224", default=C.CLIPS224); ap.add_argument("--parts", default="train"); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=3, help="crash clips"); ap.add_argument("--stride-normal", type=int, default=12); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--max-minutes", type=float, default=55); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--probe", action="store_true")
    ap.add_argument("--teacher-model", default=TEACHER); ap.add_argument("--raw")
    ap.add_argument("--vn", default="./data/vn-finetune"); ap.add_argument("--hazard-dir", default=str(C.FCW.parent / "results/fcw/hazard_label/out"))
    ap.add_argument("--holdout-lock", default="./data/data_engine/holdout_lock.json")
    a = ap.parse_args(argv)
    if a.cmd == "teacher": return run_teacher(a)
    if a.cmd == "teacher_lc": return run_teacher_lc(a)
    if a.cmd == "build_lc": return build_lc(a)
    if a.cmd == "filter":
        rows, rates = filter_rows([json.loads(l) for l in Path(a.raw).read_text().splitlines() if l.strip()])
    else:
        man = [json.loads(l) for l in (Path(a.vn) / "manifest.jsonl").read_text().splitlines() if l.strip()]
        hz = {}
        for f in Path(a.hazard_dir).glob("*.jsonl"):
            for l in f.read_text().splitlines():
                if l.strip(): r = json.loads(l); hz[r["clip"]] = r
        hold = []
        if Path(a.holdout_lock).exists():
            hold = [v["group"].split(":", 1)[-1] for v in json.loads(Path(a.holdout_lock).read_text())["videos"] if v["group"].startswith("yt:")]
        rows = vn_rows(man, hz, hold)
        rates = dict(n=len(rows), clips=len({r["clip"] for r in rows}), by_label=dict(Counter(C.CLASSES[r["label"]] for r in rows)), hazard=dict(Counter(r["hazard"] for r in rows)))
    Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(json.dumps(rates))


if __name__ == "__main__":
    main()
