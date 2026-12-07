"""v2 data builder: v1 sample rows (SAME train/val/test split, SAME targets) -> rows with real frames on disk. CPU only.
  python r2_data.py --samples v1_samples/samples_train_teacher.jsonl --split train --video-root /Volumes/DATA\\ Dev/data/vn-finetune --out OUT [--n-frames 6] [--store-side 640] [--limit N]
For every row: N_FRAMES (default 6) time-ordered frames spread over the 2 s window (16 frames at 8 fps) that ended at v1's window end, decoded from the ORIGINAL mp4 (854x480 for 90% of clips), stored as JPEG q92
(long side <= --store-side, default 640) under OUT/frames/<clip>/<video-frame>.jpg (shared between windows of a clip); culprit close-up crop (original resolution, box +20%) under OUT/crops/. The box itself stays in the row
(normalised) and is drawn on the last frame at load time (r2_common.load_images, flag --mark box|crop|both|none, default both) so the SAME files serve every flag setting.
Targets (`text`, `hazard`, `where`, ...) are copied from v1, untouched. Writes OUT/samples_<split>.jsonl + OUT/stats_<split>.json."""
import argparse, json, os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import r2_common as C
K = C.K


def read_frames(path, idxs):
    """sequential decode (as fcw_student.decode_rgb does) -> {video frame: BGR uint8}; missing frames are absent."""
    cap = cv2.VideoCapture(str(path)); lo, hi, want, got, at = min(idxs), max(idxs), set(idxs), {}, min(idxs)
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    while at <= hi:
        ok, f = cap.read()
        if not ok: break
        if at in want: got[at] = f
        at += 1
    cap.release(); return got


def store(frame_bgr, path, side):
    h, w = frame_bgr.shape[:2]; sc = min(1.0, side / max(w, h))
    im = frame_bgr if sc == 1.0 else cv2.resize(frame_bgr, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 92]); return os.path.getsize(path)


def build_clip(clip, rows, m, video_root, out, n_frames, side):
    plan = []
    for r in rows:
        f = C.sample_frames(m, r, n_frames)
        if f is not None: plan.append((r, f))
    if not plan: return [], dict(dropped_short=len(rows))
    need = sorted({i for _, f in plan for i in f}); got = read_frames(Path(video_root) / m["file"], need)
    nbytes, res, res_any, outr, dropped = 0, None, None, [], 0
    for i in need:
        if i in got: nbytes += store(got[i], out / "frames" / clip / f"{i}.jpg", side)
    for r, f in plan:
        if any(i not in got for i in f): dropped += 1; continue
        crop = None
        if r.get("box"):
            from PIL import Image
            last = Image.fromarray(cv2.cvtColor(got[f[-1]], cv2.COLOR_BGR2RGB)); c = C.crop_box(last, r["box"])
            crop = f"crops/{r['id'].replace('@', '_')}.jpg"; (out / crop).parent.mkdir(parents=True, exist_ok=True); c.save(out / crop, quality=92); nbytes += os.path.getsize(out / crop)
        h, w = got[f[-1]].shape[:2]; res = (w, h)
        outr.append(dict(r, frames=[f"frames/{clip}/{i}.jpg" for i in f], vframes=f, crop=crop, orig_wh=[w, h]))
    return outr, dict(bytes=nbytes, dropped_missing_frames=dropped, wh=res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--split", required=True, choices=["train", "val", "test"]); ap.add_argument("--manifest", default=str(C.HERE / "v1_samples" / "manifest.jsonl"))
    ap.add_argument("--video-root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n-frames", type=int, default=C.N_FRAMES); ap.add_argument("--store-side", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (smoke)"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = {m["clip"]: m for m in K.read_jsonl(a.manifest)}; rows = K.read_jsonl(a.samples)
    assert all(r["split"] == a.split for r in rows), f"file is not all split={a.split}"
    byclip = {}
    for r in rows: byclip.setdefault(r["clip"], []).append(r)
    clips = sorted(byclip)[: a.limit or None]
    with ThreadPoolExecutor(a.workers) as ex: res = list(ex.map(lambda c: build_clip(c, byclip[c], man[c], a.video_root, out, a.n_frames, a.store_side), clips))
    new = [r for rr, _ in res for r in rr]; st = Counter()
    for _, s in res:
        for k, v in s.items():
            if k == "wh": continue
            st[k] += v
    # leak guard (as v1): no source video shared with the other splits is checked at the manifest level by v1; here only re-assert this file is one split
    K.write_jsonl(out / f"samples_{a.split}.jsonl", new)
    stats = dict(split=a.split, v1_rows=len(rows), v2_rows=len(new), clips=len(clips), n_frames=a.n_frames, store_side=a.store_side, bytes_mb=round(st["bytes"] / 1e6, 1), dropped_short_clip=st["dropped_short"],
                 dropped_missing_frames=st["dropped_missing_frames"], with_box=sum(1 for r in new if r.get("box")), orig_resolution=dict(Counter(f"{r['orig_wh'][0]}x{r['orig_wh'][1]}" for r in new)),
                 unique_jpgs=len(list((out / "frames").rglob("*.jpg"))) if (out / "frames").exists() else 0, hazard=dict(Counter(r["hazard"] for r in new)))
    (out / f"stats_{a.split}.json").write_text(json.dumps(stats, indent=1)); print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
