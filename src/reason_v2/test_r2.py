"""Unit tests (no model download): python test_r2.py  (or pytest). Needs torch, numpy, PIL, opencv."""
import json
import numpy as np
import torch
import r2_common as C
K = C.K


def test_parser_roundtrip_and_canon():
    t = K.fmt("car", "left near", "cut_in", "a white car cuts into our lane", "brake"); p = K.parse(t)
    assert p == dict(hazard="car", where="left near", action="cut_in", reason="a white car cuts into our lane", advice="brake")
    assert K.parse("HAZARD: dragon | WHERE: left near | ACTION: cut_in | REASON: x | ADVICE: brake") is None      # enum validated
    assert K.parse(K.fmt("none", "none", "none", "calm road", "keep"))["hazard"] == "none"
    assert K.parse(K.fmt("car", "unknown", "other", "x", "slow"))["where"] == "unknown"
    z = "**HAZARD:** Car\nWHERE: left near\nACTION: cut_in\nREASON: it cuts in.\nADVICE: brake"                     # zero-shot style answer
    assert K.parse(C.canon(z))["hazard"] == "car" and K.parse(C.canon(z))["advice"] == "brake"
    assert C.canon(t) == t                                                                                          # no-op on canonical text
    assert K.parse(C.canon("Sure! Here you go:\n```\n" + t + "\n```")) is not None
    assert K.parse(C.canon("I think there is a car.")) is None


def test_loss_mask_only_answer_tokens():
    ans = [[7, 8, 9, 2], [5, 2]]                                                    # answer + eos token ids per row
    ids = torch.tensor([[1, 1, 3, 3, 3, 7, 8, 9, 2, 0, 0], [1, 3, 3, 3, 3, 3, 3, 5, 2, 0, 0]]); am = (ids != 0).long(); am[0, :2] = 1
    am = torch.tensor([[1] * 9 + [0] * 2, [1] * 9 + [0] * 2])
    lab = C.make_labels(ids, am, ans)
    assert lab[0].tolist() == [-100] * 5 + [7, 8, 9, 2, -100, -100]
    assert lab[1].tolist() == [-100] * 7 + [5, 2, -100, -100]                         # prompt tokens, image tokens and padding never get a loss
    try: C.make_labels(ids, am, [[7, 8, 9, 3], [5, 2]]); raise SystemExit("mask accepted a wrong tail")
    except AssertionError: pass


def test_frame_mapping():
    ev = dict(**{"class": "near_miss"}, fps=30.0, frames=150, event_time=4.8)           # impact at video frame 144
    last, want = C.v1_cache_frames(ev); assert last == 144 and want[-1] == 144 and len(want) in (39, 40)
    s = dict(o=-16, ef=None); f = C.sample_frames(ev, s, 6)
    assert len(f) == 6 and f == sorted(f) and f[-1] == want[len(want) - 1 - 16] and f[0] == want[len(want) - 1 - 16 - 15]      # window ends 16 cache frames (2 s) before the impact, spans 15 cache frames
    s4 = C.sample_frames(ev, dict(o=-4, ef=None), 6); assert s4[-1] == want[-1 - 4]
    nm = dict(**{"class": "normal"}, fps=30.0, frames=300, event_time=None); f = C.sample_frames(nm, dict(o=None, ef=0.5), 6); assert len(f) == 6 and f[-1] < 299
    short = dict(**{"class": "near_miss"}, fps=30.0, frames=40, event_time=1.3); assert C.sample_frames(short, dict(o=-4, ef=None)) is None      # v1 dropped clips with <16 cached frames


def test_box_and_crop():
    from PIL import Image
    im = Image.fromarray(np.full((270, 480, 3), 100, np.uint8)); b = C.draw_box(im, (0.25, 0.25, 0.75, 0.75)); a, o = np.asarray(b), np.asarray(im)
    d = (a != o).any(-1); assert d.sum() > 0 and not d[100:170, 200:280].any()           # only a thin outline, interior untouched
    assert (a[d] == [255, 40, 40]).all() and (np.asarray(im) == o).all()                  # original not modified
    c = C.crop_box(im, (0.4, 0.4, 0.6, 0.6)); assert max(c.size) <= 224 and min(c.size) >= 1


def test_prompt_variants():
    assert "red box" in C.prompt_text(6, True, True) and "close-up" in C.prompt_text(6, True, True)
    assert "No object is marked" in C.prompt_text(6, False, False) and "red box" not in C.prompt_text(6, False, True)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
    print("TESTS OK")
