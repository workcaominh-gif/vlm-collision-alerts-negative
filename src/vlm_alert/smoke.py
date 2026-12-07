"""CPU smoke test (about a minute): synthetic clips224 cache -> extract.py (stub tower) -> train.py -> evaluate.py --test.
Checks the plumbing and that the head can learn an easy synthetic cue; the numbers mean nothing about Nexar.
  python eval/fcw/vlm_alert/smoke.py            (needs torch, numpy, pandas, cv2; scikit-learn optional: a numpy stand-in is used if it cannot be imported)
"""
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

import config as C


def _sklearn_fallback():
    try:
        import sklearn.metrics  # noqa: F401
        return False
    except Exception:  # noqa: BLE001 - broken wheels on some dev Macs
        pass

    def ap(y, s):
        y, s = np.asarray(y), np.asarray(s, float)
        o = np.argsort(-s, kind="stable"); y = y[o]; s = s[o]
        tp = np.cumsum(y); fp = np.cumsum(1 - y)
        last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
        p, r = tp[last] / (tp[last] + fp[last]), tp[last] / max(y.sum(), 1)
        return float(np.sum(np.diff(np.r_[0, r]) * p))

    def auc(y, s):
        y, s = np.asarray(y), np.asarray(s, float)
        pos, neg = s[y == 1], s[y == 0]
        return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))

    pkg, mod = types.ModuleType("sklearn"), types.ModuleType("sklearn.metrics")
    mod.average_precision_score, mod.roc_auc_score = ap, auc
    pkg.metrics = mod
    sys.modules["sklearn"], sys.modules["sklearn.metrics"] = pkg, mod
    return True


def synth_cache(root, rng):
    """clips224-format cache: crash clips grow a bright blob over the last ~2.5 s; normal clips are noise."""
    import pandas as pd
    root.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[:224, :224]

    def clip(label, n, ramp):
        base = rng.integers(60, 120, (n, 224, 224, 3)).astype(np.float32)
        if label:
            for i in range(n):
                s = (i - (n - 1)) / 8  # seconds before the collision
                if s > -2.5:
                    r = 12 + 60 * (2.5 + s) / 2.5
                    base[i][((yy - 112) ** 2 + (xx - 112) ** 2) < r * r] = 240
        return np.clip(base, 0, 255).astype(np.uint8)

    def write(split, vid, index, label, n, alert):
        stem = f"{split}_{vid}_{index}"
        np.save(root / (stem + ".npy"), clip(label, n, True))
        times = [(i - (n - 1)) / 8 for i in range(n)]
        (root / (stem + ".json")).write_text(json.dumps(dict(id=vid, index=index, label=label, split=split, alert=alert, frames=n, times=times)))

    k = 0
    for split, nc, nn in (("train", 24, 24), ("val", 8, 8)):
        for _ in range(nc):
            k += 1; write(split, f"{k:05d}", 0, 1, 40, -2.0 if k % 2 else None)
        for _ in range(nn):
            k += 1; write(split, f"{k:05d}", 0, 0, 40, None); write(split, f"{k:05d}", 1, 0, 40, None)
    rows = []
    for part, usage in (("test-public", "Public"), ("test-private", "Private")):
        for g in (0, 1):
            for lab in (1, 0, 1, 0, 0):
                k += 1; write(part, f"{k:05d}", 0, lab, 24, None)
                rows.append(dict(id=k, target=lab, Usage=usage, group=f"{usage}{g}"))
    pd.DataFrame(rows).to_csv(root / "solution.csv", index=False)


def main():
    stubbed = _sklearn_fallback()
    import torch
    import extract, train, evaluate  # noqa: E401
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        synth_cache(td / "clips224", rng)
        extract.main(["--model", "stub", "--clips224", str(td / "clips224"), "--out", str(td / "feat"), "--device", "cpu", "--grid", "2"])
        extract.main(["--model", "stub", "--clips224", str(td / "clips224"), "--out", str(td / "feat"), "--device", "cpu", "--grid", "2"])  # resume: nothing to do
        train.main(["--feat-dir", str(td / "feat"), "--out", str(td / "out"), "--name", "smoke", "--epochs", "6", "--batch", "8", "--d", "64", "--layers", "1", "--rank-w", "0.1"])
        evaluate.main(["--ckpt", str(td / "out" / "smoke.pt"), "--feat-dir", str(td / "feat"), "--solution", str(td / "clips224" / "solution.csv"), "--test"])
        res = json.loads((td / "out" / "smoke.eval.json").read_text())
        assert res["official_test"]["missing clips"] == 0, res["official_test"]
        assert res["dev"]["causal_check_max_abs_diff"] < 1e-4, res["dev"]["causal_check_max_abs_diff"]
        assert res["dev"]["three_class"]["ALERT"]["n"] > 0
        assert res["dev"]["mAP_nexar"] > 0.6, f"head did not learn the easy cue: {res['dev']['mAP_nexar']}"
        D = __import__("data")
        c = [x for x in D.load_feats(str(td / "feat"), ("train",)) if x["label"] == 1 and x["alert"] is not None][0]
        y = D.frame_labels(c)
        assert (y == C.ALERT).any() and (y == C.OBSERVE).any() and (y == C.SILENT).any() and (y[:15] == C.IGNORE).all(), np.bincount(y + 1)
        # unlocked checkpoints must be refused
        ck = torch.load(td / "out" / "smoke.pt"); ck["locked"] = False; torch.save(ck, td / "out" / "unlocked.pt")
        try:
            evaluate.main(["--ckpt", str(td / "out" / "unlocked.pt"), "--feat-dir", str(td / "feat")]); raise AssertionError("unlocked ckpt scored")
        except SystemExit:
            pass
        # stage 2 (finetune.py) on the stub tower: unfreezes the last blocks, runs, writes a locked checkpoint that evaluate.py accepts
        import finetune
        finetune.main(["--model", "stub", "--clips224", str(td / "clips224"), "--out", str(td / "s2"), "--name", "s2", "--device", "cpu", "--grid", "2",
                       "--epochs", "3", "--batch", "4", "--seg", "24", "--blocks", "2", "--lr-head", "1e-3", "--lr-tower", "1e-3", "--patience", "0"])
        assert json.loads((td / "s2" / "s2.json").read_text())["trainable_tower_params"] > 0
        assert torch.load(td / "s2" / "s2.pt")["locked"]
    print(f"SMOKE OK (sklearn stand-in: {stubbed})")


if __name__ == "__main__":
    main()
