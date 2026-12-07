"""Teacher rationales for arm R (GPU box; NOT run on the Mac, no model download there). TRAIN rows only (asserted).
  python teacher.py gen   --samples samples_train.jsonl --out teacher_raw.jsonl [--probe] [--max-minutes 40] [--normals 300]
  python teacher.py clean --raw teacher_raw.jsonl --out teacher_clean.jsonl [--max-dup 3]
Teacher = Qwen/Qwen2.5-VL-7B-Instruct (apache-2.0; same loading code as eval/fcw/vlm_alert/rationales.py, which was run on a 4090 box on 2026-12-02) - alt Qwen/Qwen3-VL-8B-Instruct via --teacher-model (class names U).
It sees 8 frames (every 2nd of the 16-frame window); the culprit box is drawn in red on the LAST frame when culprits.json gave one. It is CONDITIONED on the culprit class + action (+ side) but told to
describe the motion and the reason in its own words, one sentence <= 20 words, varied wording. Sampling (T=0.8, top_p 0.9) for diversity.
Consistency filter (clean): names the same object class as the label (synonyms; `other` unchecked), has a motion word, 6..20 words, no prompt/annotation echo (told, box, red, frame, image ...),
and a sentence is kept at most --max-dup times (kills the 168-distinct-in-3585 failure of D2). Prints keep rates, distinct-sentence ratio before/after.
"""
import argparse, json, re, time
from collections import Counter
from pathlib import Path
import numpy as np
import common as K
import rationales as RT   # vlm_alert: hazard_of, MOTION_WORDS, TOLD, clip_words

TEACHER = RT.TEACHER
PROMPT_EV = ("These 8 frames are consecutive moments (about 2 seconds) from a car dashcam; the camera car is ours. {box}The most dangerous road user for our car is a {hazard}{act}{side}. "
             "Looking only at what is visible, write ONE sentence of at most 20 words saying what that {hazard} is doing relative to our car and why that is dangerous. "
             "Use your own words, name the {hazard}, describe its motion, do not mention frames, boxes, colours of boxes, or these instructions. Output only the sentence.")
PROMPT_NO = ("These 8 frames are consecutive moments (about 2 seconds) from a car dashcam; the camera car is ours. No collision is about to happen. "
             "Write ONE sentence of at most 20 words describing the traffic around us (road users and what they do) and why it is safe to keep driving. "
             "Use your own words, do not mention frames or these instructions. Output only the sentence.")
ACT_TXT = dict(cut_in="cutting into our lane", crossing="crossing our path", braking_ahead="braking ahead of us", oncoming="coming toward us", merging="merging into our lane", door="opening a door", other="")
ECHO = re.compile(r"\b(frame|frames|box|boxes|red|image|video|instruction|told|prompt|dashcam|camera car)\b", re.I)


def draw_box(img, box):
    import cv2
    h, w = img.shape[:2]; x1, y1, x2, y2 = [int(v * s) for v, s in zip(box, (w, h, w, h))]
    out = np.ascontiguousarray(img.copy()); cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2); return out


def job_for(s, meta):
    e = K.end_frame(meta, s); w = K.window(meta, e)
    idx = list(range(1, 16, 2)); imgs = [w[i] for i in idx]
    if s.get("box"): imgs[-1] = draw_box(imgs[-1], s["box"])
    if s["hazard"] == "none": return PROMPT_NO, imgs
    side = f", on the {s['where']} of the road" if s["where"] not in ("unknown", "none") else ""
    act = f" that is {ACT_TXT.get(s['action'], '')}" if ACT_TXT.get(s["action"]) else ""
    box = "The road user in the red box on the last frame is the one that matters. " if s.get("box") else ""
    return PROMPT_EV.format(box=box, hazard=s["hazard"], act=act, side=side), imgs


def run_gen(a):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    rows = K.read_jsonl(a.samples); assert all(r["split"] == "train" for r in rows), "teacher runs on TRAIN rows only"
    ev = [r for r in rows if r["hazard"] != "none"]; no = [r for r in rows if r["hazard"] == "none"][: a.normals]; rows = ev + no
    idx = K.cache_index(a.cache); out = Path(a.out)
    done = {(r["clip"], r["o"]) for r in K.read_jsonl(out)} if out.exists() else set()
    proc = AutoProcessor.from_pretrained(a.teacher_model, min_pixels=224 * 224, max_pixels=336 * 336); proc.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.teacher_model, dtype=torch.bfloat16, device_map="cuda").eval()
    t0, n, jobs = time.time(), 0, []

    def flush(f):
        nonlocal n, jobs
        if not jobs: return
        txt = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"} for _ in im] + [{"type": "text", "text": p}]}], add_generation_prompt=True) for _, p, im in jobs]
        inp = proc(text=txt, images=[Image.fromarray(i) for _, _, im in jobs for i in im], padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad(): o = model.generate(**inp, max_new_tokens=48, do_sample=True, temperature=0.8, top_p=0.9)
        for (s, _, _), raw in zip(jobs, proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)):
            f.write(json.dumps(dict(clip=s["clip"], o=s["o"], split="train", hazard=s["hazard"], raw=raw.strip())) + "\n"); n += 1
        f.flush(); jobs = []; print(f"windows {n}  {n / (time.time() - t0):.2f}/s  {(time.time() - t0) / 60:.1f} min", flush=True)

    with out.open("a") as f:
        for s in rows:
            if (s["clip"], s["o"]) in done or s["clip"] not in idx: continue
            p, im = job_for(s, idx[s["clip"]]); jobs.append((s, p, im))
            if len(jobs) >= a.batch: flush(f)
            if a.probe and n >= 2: break
            if (time.time() - t0) / 60 > a.max_minutes: print("time budget reached", flush=True); break
        flush(f)


def keep_text(raw, hazard):
    t = RT.clip_words(raw.split("\n")[0], 20)
    if len(t.split()) < 6 or ECHO.search(t) or RT.TOLD.search(t): return t, False
    if hazard not in ("none", "other") and RT.hazard_of(t) != hazard: return t, False   # must name the labelled class
    if hazard != "none" and not any(w in t.lower() for w in RT.MOTION_WORDS): return t, False
    return t, True


def clean(rows, max_dup=3):
    out, seen, st = [], Counter(), Counter()
    for r in rows:
        assert r["split"] == "train"
        t, ok = keep_text(r["raw"], r["hazard"]); k = t.lower()
        if ok and seen[k] >= max_dup: ok = False; st["dropped_dup"] += 1
        if ok: seen[k] += 1
        st["kept" if ok else "dropped"] += 1
        out.append(dict(clip=r["clip"], o=r["o"], split="train", hazard=r["hazard"], reason=t, kept=ok))
    stats = dict(n=len(out), kept=st["kept"], keep_rate=round(st["kept"] / max(len(out), 1), 3), dup_dropped=st["dropped_dup"],
                 before=K.distinct_stats([RT.clip_words(r["raw"].split("\n")[0]) for r in rows]), after=K.distinct_stats([r["reason"] for r in out if r["kept"]]))
    return out, stats


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gen", "clean"]); ap.add_argument("--samples"); ap.add_argument("--raw"); ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=K.P["vn_cache"]); ap.add_argument("--teacher-model", default=TEACHER); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=40); ap.add_argument("--normals", type=int, default=300); ap.add_argument("--probe", action="store_true"); ap.add_argument("--max-dup", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "gen": return run_gen(a)
    out, stats = clean(K.read_jsonl(a.raw), a.max_dup); K.write_jsonl(a.out, out); print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
