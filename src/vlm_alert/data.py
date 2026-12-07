"""Feature loading, frame labels and the score adapter that lets fcw_student.validate / score_test / official score a feature model."""
import contextlib
import json
from pathlib import Path

import numpy as np

import config as C


def load_feats(feat_dir, parts):
    """Clips of `parts` with extracted features: fcw_student.load_cache's dicts, `array` = the feature .npy ([F, K, D] fp16)."""
    S = C.student()
    clips = []
    for part in parts:
        clips += S.load_cache(feat_dir, part)
    return clips


def feat_meta(feat_dir):
    f = Path(feat_dir) / "feat_meta.json"
    if not f.exists():
        raise SystemExit(f"{f} missing: run extract.py first")
    return json.loads(f.read_text())


def frame_labels(c, aw=None, safe=None, obs_max=None, gap=None):
    """int array [frames] in {SILENT, OBSERVE, ALERT, IGNORE}. Windows that end before frame 15 are never supervised
    (R3 only scores full 16-frame windows: fcw_student._plan)."""
    d = C.LABEL_DEFAULTS
    aw, safe, obs_max, gap = (d[k] if v is None else v for k, v in (("alert_window", aw), ("safe", safe), ("obs_max", obs_max), ("silent_gap", gap)))
    S = C.student()
    n = c["frames"]
    t = np.asarray(c["times"][:n], dtype=float)
    y = np.full(n, C.SILENT)
    if c["label"] == 1:
        al = c.get("alert")  # Nexar time_of_alert relative to the collision (negative) or None
        start = al if (al is not None and al < -aw) else -safe
        start = max(start, -obs_max)
        y[:] = C.IGNORE
        y[t <= start - gap] = C.SILENT
        y[(t >= start) & (t < -aw)] = C.OBSERVE
        y[t >= -aw] = C.ALERT
    y[: S.FRAMES - 1] = C.IGNORE
    return y


def risk_target(y):
    """binary risk head (the R3 target): 1 on ALERT frames, 0 on SILENT, ignored on OBSERVE / gap."""
    r = np.full(len(y), -1, dtype=np.int64)
    r[y == C.SILENT], r[y == C.ALERT] = 0, 1
    return r


def to_score(logits3, risk_logit, variant):
    """logits3 [..,3], risk_logit [..] (numpy) -> risk in 0..1 scored like R3's sigmoid output."""
    z = logits3 - logits3.max(-1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    if variant == "alert":
        return p[..., C.ALERT]
    if variant == "risk":
        return 1.0 / (1.0 + np.exp(-risk_logit))
    if variant == "alert+observe":
        return np.clip(p[..., C.ALERT] + 0.5 * p[..., C.OBSERVE], 0, 1)
    raise ValueError(variant)


@contextlib.contextmanager
def scoring_as_student(per_frame):
    """per_frame: {feature path: risk[F]}. Inside the block fcw_student.score_windows reads those risks, so S.validate,
    S.lead_times, S.score_test and S.official run unchanged on our model (a window ending at frame e = the score at e)."""
    S = C.student()
    old = S.score_windows

    def fake(model, items, device, batch=32):
        return np.asarray([per_frame[c["array"]][e] for c, e in items], dtype=float)

    S.score_windows = fake
    try:
        yield S
    finally:
        S.score_windows = old
