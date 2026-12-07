"""Shared settings for the VLM-vision alert head (see docs/vlm_alert_plan_2026-12-02.md).
Everything about data, labels and scoring is reused from eval/fcw (fcw_student.py, kdvn_badas.py); this file only
wires the paths and holds the label/training defaults that differ from R3.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FCW = HERE.parent  # eval/fcw
for p in (str(HERE), str(FCW)):
    if p not in sys.path:
        sys.path.insert(0, p)

# ----------------------------------------------------------------------------- box paths (same layout as kdvn_badas.py / vn_finetune.py)
CLIPS224 = os.environ.get("VLM_CLIPS224", "./work/ramp/clips224")      # fcw_student.build_cache output: {split}_{id}_{index}.npy/.json
FEAT_DIR = os.environ.get("VLM_FEAT", "./work/ramp/vlm_feat")          # frozen vision-tower features (this folder's extract.py)
SOLUTION = os.environ.get("VLM_SOLUTION", "./work/ramp/nexar/solution.csv")  # Nexar's own solution.csv
OUT_DIR = os.environ.get("VLM_OUT", "./work/ramp/vlm_out")
PARTS_TRAIN, PARTS_DEV = ("train",), ("val",)
PARTS_TEST = ("test-public", "test-private")   # official test: scored only by evaluate.py --test, after the checkpoint is locked

# ----------------------------------------------------------------------------- model ids (verified to resolve on huggingface.co on 2026-12-02)
PRIMARY = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
FALLBACK = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

# ----------------------------------------------------------------------------- labels (seconds relative to the collision; times <= 0)
SILENT, OBSERVE, ALERT, IGNORE = 0, 1, 2, -1
CLASSES = ("SILENT", "OBSERVE", "ALERT")
LABEL_DEFAULTS = dict(
    alert_window=1.5,   # ALERT: [-alert_window, 0)  = fcw_student.WINDOW, the R3 positive window
    safe=2.5,           # OBSERVE start when the clip has no Nexar time_of_alert (= fcw_student.SAFE)
    obs_max=4.0,        # OBSERVE never starts earlier than this
    silent_gap=1.0,     # frames between SILENT and the OBSERVE start are ignored (the exact onset is uncertain)
)
SCORES = ("alert", "risk", "alert+observe")   # how the 3-class output + risk head become the one number scored like R3


def student():
    """fcw_student (reused: cache layout, validate, lead_times, score_test, official)."""
    import fcw_student
    return fcw_student
