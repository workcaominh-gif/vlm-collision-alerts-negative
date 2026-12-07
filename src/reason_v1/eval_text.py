"""Metrics + side-by-side sheet for arm R generations (pure numpy/cv2; no model). Never touches the official Nexar test: inputs are VN val/test sample rows only.
fields vs labels | grounding (named class == culprit class; heat peak inside culprit box; predicted side == side of the heat peak) | text quality (parse rate, distinct ratio, length, copy-from-train rate)."""
from collections import Counter
import numpy as np
import common as K


def peak_cell(heat):
    i = int(np.argmax(heat)); return i % 14, i // 14   # (col, row)


def box_has_cell(box, cx, cy, pad=0.0):
    x1, y1, x2, y2 = box; x, y = (cx + 0.5) / 14, (cy + 0.5) / 14
    return x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad


def metrics(rows, texts, heats=None, train_rows=()):
    """rows: gt sample dicts; texts: generated strings; heats: [14,14] arrays or None. -> dict (U-free: all computed from the inputs)."""
    P = [K.parse(t) for t in texts]; ok = [p is not None for p in P]; n = len(rows)
    out = dict(n=n, parse_rate=round(sum(ok) / max(n, 1), 4))
    def acc(f, sel=lambda r: True, g=lambda r, f=None: None):
        idx = [i for i, r in enumerate(rows) if sel(r)]
        hit = sum(1 for i in idx if ok[i] and f(P[i], rows[i])); return dict(n=len(idx), acc=round(hit / max(len(idx), 1), 4))   # unparsed outputs count as wrong
    ev = lambda r: r["hazard"] != "none"; kw = lambda r: r["where"] not in ("unknown", "none")
    out["hazard_all"] = acc(lambda p, r: p["hazard"] == r["hazard"])
    out["hazard_events"] = acc(lambda p, r: p["hazard"] == r["hazard"], ev)
    out["action_events"] = acc(lambda p, r: p["action"] == r["action"], ev)
    out["side_known"] = acc(lambda p, r: p["where"].split()[0] == r["where"].split()[0], kw)
    out["where_known"] = acc(lambda p, r: p["where"] == r["where"], kw)
    out["advice"] = acc(lambda p, r: p["advice"] == r["advice"])
    out["is_hazard_vs_none"] = acc(lambda p, r: (p["hazard"] != "none") == (r["hazard"] != "none"))
    # majority baselines from the train rows (what a blind model gets)
    if len(train_rows):
        mj = lambda f: Counter(r[f] for r in train_rows).most_common(1)[0][0]
        for f, sel in (("hazard", ev), ("action", ev), ("advice", lambda r: True)):
            m = mj(f); idx = [r for r in rows if sel(r)]; out[f"majority_{f}"] = round(sum(r[f] == m for r in idx) / max(len(idx), 1), 4)
    # grounding
    cul = [i for i, r in enumerate(rows) if r.get("box")]
    out["ground_class_vs_culprit"] = dict(n=len(cul), acc=round(sum(ok[i] and P[i]["hazard"] == rows[i]["hazard"] for i in cul) / max(len(cul), 1), 4))
    if heats is not None:
        pk = [peak_cell(h) for h in heats]
        out["heat_peak_in_culprit_box"] = dict(n=len(cul), rate=round(sum(box_has_cell(rows[i]["box"], *pk[i], pad=0.07) for i in cul) / max(len(cul), 1), 4))
        sd = [i for i in range(n) if ok[i] and P[i]["where"] not in ("none", "unknown") and rows[i]["hazard"] != "none"]
        out["pred_side_vs_heat_peak_side"] = dict(n=len(sd), agree=round(sum(P[i]["where"].split()[0] == K.side_of_cell(pk[i][0]) for i in sd) / max(len(sd), 1), 4))
    # text
    rs = [p["reason"] for p in P if p]
    out["text"] = K.distinct_stats(rs); out["text"]["over_20_words"] = round(float(np.mean([len(r.split()) > 20 for r in rs])), 4) if rs else 0.0
    tr = set(K.sentences([r["reason"] for r in train_rows]))
    out["text"]["copied_from_train"] = round(float(np.mean([r.lower() in tr for r in rs])), 4) if rs else 0.0
    out["text"]["gt_distinct_ratio_same_rows"] = K.distinct_stats([r["reason"] for r in rows])["distinct_sentence_ratio"]
    return out


def make_sheet(items, path, cols=2, cell=224):
    """items: dicts(frame uint8 [H,W,3] RGB, heat [14,14], gt text, pred text, id). One tile = frame | heat overlay, then GT and generated lines. Written as a jpg."""
    import cv2
    tiles = []
    for it in items:
        f = cv2.resize(np.asarray(it["frame"]), (cell, cell)); h = it.get("heat")
        if h is not None:
            hm = np.asarray(h, dtype=np.float32); hm = hm / max(float(hm.max()), 1e-6); hm = cv2.resize(hm, (cell, cell), interpolation=cv2.INTER_CUBIC)
            col = cv2.applyColorMap((np.clip(hm, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]; ov = (0.55 * f + 0.45 * col).astype(np.uint8)
        else: ov = f.copy()
        if it.get("box"):
            x1, y1, x2, y2 = [int(v * cell) for v in it["box"]]; cv2.rectangle(ov, (x1, y1), (x2, y2), (255, 255, 255), 1)
        txt = np.full((cell, cell * 2, 3), 255, np.uint8); y = 12
        for tag, s, colr in (("ID", it["id"], (90, 90, 90)), ("GT", it["gt"], (0, 110, 0)), ("GEN", it["pred"], (150, 0, 0))):
            line = f"{tag}: {s}"
            while line and y < cell - 4:
                cut = line[:62]; sp = cut.rfind(" ") if len(line) > 62 else len(cut); sp = sp if sp > 20 else len(cut)
                cv2.putText(txt, line[:sp], (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, colr, 1, cv2.LINE_AA); y += 13; line = "   " + line[sp:].strip() if line[sp:].strip() else ""
            y += 3
        tiles.append(np.concatenate([f, ov, txt], 1))
    while len(tiles) % cols: tiles.append(np.full_like(tiles[0], 255))
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.concatenate(rows, 0)[:, :, ::-1]); return str(path)
