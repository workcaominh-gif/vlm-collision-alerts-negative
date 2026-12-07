"""Decode ONLY the VN clips that arm R needs (the clips in the sample files) to the 224 / 8 fps caches that fcw_student.build_cache writes (same format as vn_finetune cache).
Events: 40 frames ending at the impact (as vn_finetune.vn_rows); normals: 32 frames (smaller than vn_finetune's 80, to keep the cache ~3 GB: U, disk on the box not checked).
  python r_cache.py --samples samples_train.jsonl samples_val.jsonl samples_test.jsonl --vn ./work/data/vn/vn-finetune --out ./work/work/vn224 --code-dir ./work/code"""
import argparse
import common as K


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--samples", nargs="+", required=True); ap.add_argument("--vn", default=K.P["vn_root"]); ap.add_argument("--out", default=K.P["vn_cache"])
    ap.add_argument("--code-dir", default=K.P["code_dir"]); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--normal-frames", type=int, default=32)
    a = ap.parse_args(); K.sys.path.insert(0, a.code_dir)
    import fcw_student as S, vn_finetune as V
    need = {r["clip"] for f in a.samples for r in K.read_jsonl(f)}
    rows = [dict(r, n=(a.normal_frames if r["end"] is None else r["n"])) for r in V.vn_rows(a.vn, V.read_manifest(a.vn)) if r["id"] in need]
    print("clips to decode:", len(rows), "of", len(need)); S.build_cache(rows, a.out, workers=a.workers)


if __name__ == "__main__":
    main()
