"""CPU smoke for arm R: no model download, no GPU. /opt/homebrew/bin/python3.10 eval/fcw/reason/smoke.py -> SMOKE_R OK
Real VN labels (5 clips from the DATA manifest) -> targets printed; synthetic culprits + synthetic 224 cache + stub trunk/LM; 1 train step; evaluate.py end to end (sheet, latency); parse/metrics on
perfect + corrupted outputs; teacher consistency filter on fake teacher text. Stubs are marked: the numbers it prints are NOT results."""
import json, sys, tempfile, types
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common as K
import build_data as BD
import eval_text as ET
import r_model as M
import teacher as TE
sys.path.insert(0, str(K.VLM))
import smoke_d as SD
DT, G = 16, (8, 14, 14)


class StubTrunk:
    grid, dim = G, DT
    def __init__(self):
        self.module = nn.Module(); self.module.conv = nn.Conv3d(3, DT, (2, 16, 16), (2, 16, 16)); self.module.g = nn.Parameter(torch.randn(DT)); self.blocks = []
    def tokens(self, x): return self.module.conv(x).flatten(2).transpose(1, 2)
    def heat(self, tok): return torch.relu((tok * self.module.g).sum(-1)).reshape(-1, 8, 14, 14).mean(1)


class Tok(SD.StubTok): pass


def build(a, dev=None):
    torch.manual_seed(0); SD.V = 4096
    lm = SD.StubLM(); lm.embed = nn.Embedding(4096, SD.DL)
    return M.ArmR(StubTrunk(), lm, lm.embed.weight.detach(), Tok(), d_lm=SD.DL, n_tokens=8, lora_rank=4, use_heat=not getattr(a, "no_heat", False))


def main():
    DATA = Path(K.P["vn_root"])
    if not (DATA / "manifest.jsonl").exists(): print("DATA manifest missing: plug in the DATA"); sys.exit(2)
    man = K.read_jsonl(DATA / "manifest.jsonl"); hz = BD.load_hazards(K.P["hazard_dir"])
    ev = [m for m in man if m["split"] == "train" and m["clip"] in hz and int(m["usable"]) and float(hz[m["clip"]]["confidence"]) >= 0.5][:4]
    nm = [m for m in man if m["split"] == "train" and m["class"] == "normal" and int(m["usable"]) and len(m["note"].split()) > 8][:1]
    sub = ev + nm
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # synthetic culprits for the first 2 event clips (schema of label/merge_labels.py: {clip: {culprit, cls, objs: {o: [{tid, cls, box, culprit}]}}})
        cul = {ev[0]["clip"]: dict(culprit=3, cls="truck", objs={str(o): [dict(tid=3, cls="truck", box=[0.05 + 0.02 * k, 0.5, 0.3 + 0.02 * k, 0.9], culprit=True)] for k, o in enumerate(range(-16, 1))}),
               ev[1]["clip"]: dict(culprit=1, cls="car", objs={str(o): [dict(tid=1, cls="car", box=[0.62, 0.45, 0.75, 0.6], culprit=True)] for o in range(-16, 1)})}
        (td / "cul.json").write_text(json.dumps(cul))
        rows, st = BD.build(sub, hz, BD.load_culprits(td / "cul.json"), {}, "train", 0.5)
        print("== TARGETS (real VN labels; WHERE from synthetic culprit boxes for clips 1-2 only) ==")
        for r in rows[::2]: print(r["id"], "|", r["text"])
        print("== build stats ==", json.dumps(dict(st), indent=0), "sources", {s: sum(r["reason_source"] == s for r in rows) for s in ("teacher", "note", "template")})
        r0 = next(r for r in rows if r["clip"] == ev[0]["clip"]); r1 = next(r for r in rows if r["clip"] == ev[1]["clip"])
        assert r0["where"].startswith("left") and r1["where"].startswith("right") and r0["hazard"] == "truck"
        # synthetic cache for these clips (40 frames events / 60 normals), stub-sized
        cd = td / "cache"; cd.mkdir(); rng = np.random.default_rng(0)
        for m in sub:
            n = 40 if m["class"] != "normal" else 60
            np.save(cd / f"{m['clip']}.npy", rng.integers(0, 255, (n, 224, 224, 3), dtype=np.uint8)); (cd / f"{m['clip']}.json").write_text(json.dumps(dict(id=m["clip"], frames=n)))
        # train/dev files: same clips tagged train / val (smoke only; the real runs use disjoint source videos and the assert in train.py)
        K.write_jsonl(td / "tr.jsonl", rows); dv = [dict(r, split="val", source_video="dev_" + r["source_video"]) for r in rows]; K.write_jsonl(td / "dv.jsonl", dv)
        import r_train as TR
        TR.main(["--samples", str(td / "tr.jsonl"), "--dev", str(td / "dv.jsonl"), "--cache", str(cd), "--out", str(td / "out"), "--model-obj", "r_smoke", "--epochs", "1", "--batch", "4", "--max-steps", "2"])
        ck = torch.load(td / "out/armR.pt", weights_only=False); assert ck["locked"] and ck["cfg"]["use_heat"] and not any(k.startswith(("lm.", "trunk_module.")) and not k.endswith((".A", ".B")) for k in ck["state"])
        print("train step OK, checkpoint keys", len(ck["state"]))
        # heat on vs off differ; heat channel starts as identity (zero-init)
        m_on, m_off = build(types.SimpleNamespace(no_heat=False)), build(types.SimpleNamespace(no_heat=True)); x = torch.randn(2, 3, 16, 224, 224)
        v_on, h_on = m_on.sees(x); v_off, h_off = m_off.sees(x); assert h_off is None and h_on.shape == (2, 14, 14) and v_on.shape == v_off.shape == (2, 2 + 8, SD.DL) and not torch.allclose(v_on, v_off)
        assert m_on.check_trunk()[0]
        import r_evaluate as EV
        EV.main(["--samples", str(td / "dv.jsonl"), "--split", "val", "--train-samples", str(td / "tr.jsonl"), "--cache", str(cd), "--out", str(td / "ev"), "--model-obj", "r_smoke", "--sheet-n", "4", "--limit", "5"])
        assert (td / "ev/sheet_20.jpg").stat().st_size > 5000
        # parse + metrics: perfect outputs, then corrupted
        good = [r["text"] for r in dv]; heats = [np.eye(14)[i % 14] for i in range(len(dv))]
        mt = ET.metrics(dv, good, heats, rows); assert mt["parse_rate"] == 1 and mt["hazard_all"]["acc"] == 1 and mt["advice"]["acc"] == 1 and mt["text"]["copied_from_train"] == 1
        bad = ["HAZARD: dragon | WHERE: left near | ACTION: other | REASON: x | ADVICE: brake", "no format", ""] + good[3:]
        mb = ET.metrics(dv, bad, heats, rows); assert mb["parse_rate"] < 1 and K.parse(bad[0]) is None
        print("metrics on perfect outputs: hazard", mt["hazard_all"], "where_known", mt["where_known"], "| corrupted parse_rate", mb["parse_rate"])
        # teacher consistency filter on fake teacher text
        raw = [dict(clip="c1", o=-4, split="train", hazard="truck", raw="A white truck is cutting across our lane from the right, so a collision is likely."),
               dict(clip="c2", o=-4, split="train", hazard="truck", raw="A white truck is cutting across our lane from the right, so a collision is likely."),
               dict(clip="c3", o=-4, split="train", hazard="car", raw="The red box shows a car braking ahead"), dict(clip="c4", o=-4, split="train", hazard="car", raw="A motorbike swerves in front of us."),
               dict(clip="c5", o=-8, split="train", hazard="none", raw="Cars wait at a junction and a scooter passes slowly, nothing enters our path.")]
        cl, s = TE.clean(raw, max_dup=1); print("teacher filter:", [(r["clip"], r["kept"]) for r in cl], "keep_rate", s["keep_rate"]); assert [r["kept"] for r in cl] == [True, False, False, False, True]
        jb = TE.job_for(dict(r0, box=[0.1, 0.5, 0.3, 0.9]), dict(id="x", frames=40, array=str(cd / f"{ev[0]['clip']}.npy"))); assert len(jb[1]) == 8 and "red box" in jb[0]
    print("SMOKE_R OK")


if __name__ == "__main__":
    main()
