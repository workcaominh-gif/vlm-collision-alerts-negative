"""Arm R (reasoning) shared pieces: paths, the fixed output format + parser, box -> WHERE, text cleaning, diversity stats, window access.
Output (one line, fixed order, English; every field parseable):
  HAZARD: <car|truck|motorbike|bus|bicycle|pedestrian|animal|other|none> | WHERE: <left|centre|right> <near|far>  (or `unknown` / `none`)
  | ACTION: <cut_in|crossing|braking_ahead|oncoming|merging|door|other|none> | REASON: <= 20 words | ADVICE: <brake|slow|keep>
"""
import json, os, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
VLM = HERE.parent / "vlm_alert"
for p in (str(HERE.parent), str(VLM), str(HERE)):   # HERE ends up FIRST: arm R modules are named r_*/common/... to avoid clashing with vlm_alert's train/model/evaluate/smoke
    if p not in sys.path: sys.path.insert(0, p)

BOX = os.path.isdir("./work")
P = dict(
    vn_root=os.environ.get("R_VN_ROOT", "./work/data/vn/vn-finetune" if BOX else "./data/vn-finetune"),
    vn_cache=os.environ.get("R_VN_CACHE", "./work/work/vn224" if BOX else "./data/vn224"),   # fcw_student.build_cache output (Mac path is U: not built here)
    hazard_dir=os.environ.get("R_HAZARD_DIR", "./work/data/hazard_label" if BOX else "./eval/results/fcw/hazard_label/out"),
    culprits=os.environ.get("R_CULPRITS", "./work/data/culprits.json"),
    heat_py=os.environ.get("R_HEAT_PY", "./work/repo/edge/export/heat.py"),
    code_dir=os.environ.get("R_CODE_DIR", "./work/code"),     # VideoMAEv2 modeling_finetune.py (U: same dir kdvn_box uses; check on the box)
    out=os.environ.get("R_OUT", "./work/out/reason"),
)

HAZARDS = ("car", "truck", "motorbike", "bus", "bicycle", "pedestrian", "animal", "other")
ACTIONS = ("cut_in", "crossing", "braking_ahead", "oncoming", "merging", "door", "other")
SIDES, DEPTHS, ADVICES = ("left", "centre", "right"), ("near", "far"), ("brake", "slow", "keep")
SYN = {"motorcycle": "motorbike", "scooter": "motorbike", "person": "pedestrian", "bike": "bicycle", "cyclist": "bicycle", "van": "car", "suv": "car", "taxi": "car"}
FIELDS = ("hazard", "where", "action", "reason", "advice")

# ----------------------------------------------------------------------------- format
def norm_hazard(h):
    h = SYN.get((h or "").lower(), (h or "").lower()); return h if h in HAZARDS else ("other" if h else None)

def fmt(hazard, where, action, reason, advice):
    return f"HAZARD: {hazard} | WHERE: {where} | ACTION: {action} | REASON: {reason} | ADVICE: {advice}"

TGT_RE = re.compile(r"^\s*HAZARD:\s*([a-z_]+)\s*\|\s*WHERE:\s*([a-z]+(?: [a-z]+)?)\s*\|\s*ACTION:\s*([a-z_]+)\s*\|\s*REASON:\s*(.*?)\s*\|\s*ADVICE:\s*([a-z]+)\s*$", re.I | re.S)

def parse(text):
    """-> dict(hazard, where, action, reason, advice) or None. Values validated against the enums (invalid enum = None parse)."""
    m = TGT_RE.match(text or "")
    if not m: return None
    h, w, a, r, d = (g.strip().lower() if i != 3 else g.strip() for i, g in enumerate(m.groups()))
    ok = (h in HAZARDS + ("none",) and a in ACTIONS + ("none",) and d in ADVICES
          and (w in ("none", "unknown") or (len(w.split()) == 2 and w.split()[0] in SIDES and w.split()[1] in DEPTHS)))
    return dict(hazard=h, where=w, action=a, reason=r, advice=d) if ok else None

def words(s, n=20):
    return " ".join((s or "").replace("\n", " ").split()[:n]).strip(" .;,|")

# ----------------------------------------------------------------------------- geometry (thresholds are ours: U)
def where_from_box(box):
    """normalised (x1,y1,x2,y2) -> 'left near' etc. side by box centre (<0.4 left, >0.6 right), near if the box bottom is below 0.7 of the frame or it covers >5% of it."""
    x1, y1, x2, y2 = [float(np.clip(v, 0, 1)) for v in box]
    cx = (x1 + x2) / 2; area = max(0, x2 - x1) * max(0, y2 - y1)
    return f"{'left' if cx < 0.4 else 'right' if cx > 0.6 else 'centre'} {'near' if (y2 > 0.7 or area > 0.05) else 'far'}"

def where_from_note(s):
    """hazard_label `where_if_not_detected`, e.g. 't1: left far; t2: left near' -> the LAST position mentioned."""
    ms = re.findall(r"(left|right|centre|center)\s+(near|far)", (s or "").lower())
    return f"{ms[-1][0].replace('center', 'centre')} {ms[-1][1]}" if ms else None

def side_of_cell(ix):  # heat map column 0..13 -> side
    return "left" if ix < 5.6 else "right" if ix > 8.4 else "centre"

# ----------------------------------------------------------------------------- text cleaning (VN notes carry annotation artifacts)
BAD_CLAUSE = re.compile(r"\bbox(es)?\b|\bt[12]\b|pass\s?\d|\bsegment\b|\bseg\b|\bunsure\b|\bunclear\b|\bnot sure\b|\blabel|\bcrop\b|\bclip\b|\btile\b|title card|cab cam|\bcut\b(?! in)", re.I)

def clean_note(note, n=20):
    """Drop clauses that talk about annotation (boxes, t1/t2, passes, segments, uncertainty); '' if nothing usable remains (then a template is used)."""
    cl = [c.strip() for c in re.split(r"[;]|,(?= (?:and |then |but |next ))|\. ", note or "") if c.strip()]
    keep = [c for c in cl if not BAD_CLAUSE.search(c)]
    t = words("; ".join(keep), n)
    if re.match(r"(long drive|no crash|nothing)", t.lower()): return ""   # generic normal-clip notes ("long drive, no crash" = 323 of 677 normals)
    return t if len(t.split()) >= 4 else ""

def template_reason(hazard, action, advice):
    if hazard in (None, "none"): return "no road user is moving into our path, the road ahead is calm"
    verb = dict(cut_in="is cutting into our lane", crossing="is crossing our path", braking_ahead="is braking hard ahead", oncoming="is coming toward us in our lane",
                merging="is merging into our lane", door="has a door opening into our path").get(action, "is moving into our path")
    return f"a {hazard} {verb}" + (", braking needed now" if advice == "brake" else ", slow down" if advice == "slow" else "")

# ----------------------------------------------------------------------------- diversity
def sentences(texts):
    return [re.sub(r"\s+", " ", t.strip().lower()) for t in texts if t and t.strip()]

def distinct_stats(texts):
    s = sentences(texts); c = Counter(s)
    uni = Counter(w for t in s for w in t.split()); bi = Counter(b for t in s for b in zip(t.split(), t.split()[1:]))
    return dict(n=len(s), distinct_sentence_ratio=round(len(c) / max(len(s), 1), 4), distinct_sentences=len(c), top1_share=round(c.most_common(1)[0][1] / len(s), 4) if s else 0.0,
                mean_words=round(float(np.mean([len(t.split()) for t in s])), 2) if s else 0.0, distinct_bigram_ratio=round(len(bi) / max(sum(bi.values()), 1), 4))

# ----------------------------------------------------------------------------- windows (same as fcw_student._window / prep, without the train-time flip: a flip would swap left/right in WHERE)
FRAMES = 16
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32); STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def cache_index(cache_dir):
    """{clip id: meta + 'array'} from fcw_student.build_cache json/npy pairs (vn_*)."""
    out = {}
    for f in sorted(Path(cache_dir).glob("vn_*.json")):
        m = json.loads(f.read_text())
        if m.get("frames", 0) < FRAMES: continue
        m["array"] = str(f.with_suffix(".npy")); out[m["id"]] = m
    return out

def end_frame(meta, s):
    """sample -> window end frame in the clip array. Events: o frames before the LAST frame (= impact; 8 fps). Normals: fraction s['ef'] of the usable range."""
    if s["o"] is not None: return int(meta["frames"] - 1 + s["o"])
    return int(FRAMES - 1 + s["ef"] * max(meta["frames"] - FRAMES, 0))   # normals: fraction of the usable range

def window(meta, e):
    arr = np.load(meta["array"], mmap_mode="r"); return np.asarray(arr[[max(0, e - FRAMES + 1 + j) for j in range(FRAMES)]])  # uint8 [16,224,224,3]

def prep_np(x):
    """uint8 [B,16,H,W,3] numpy -> float32 [B,3,16,H,W] normalised."""
    x = (x.astype(np.float32) / 255 - MEAN) / STD; return np.ascontiguousarray(x.transpose(0, 4, 1, 2, 3))

def read_jsonl(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def write_jsonl(p, rows): Path(p).write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
