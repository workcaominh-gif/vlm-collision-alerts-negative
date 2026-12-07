"""CPU smoke for arm D (stub trunk + stub LM + stub tokenizer, synthetic clips; no downloads, no GPU).
  /opt/homebrew/bin/python3.10 eval/fcw/vlm_alert/smoke_d.py       ->  SMOKE_D OK
Checks: shapes; head independent of the text (fast path == head inside the text pass); lambda=0 identical with/without a rationale file; trunk hash unchanged for k=0 and changed
for k=1; text generation + decision parsing + latency fields; rationale filter + VN leak guard; eval_real on synthetic scores (slices, bootstrap, replay, agreement, pass condition)."""
import json, sys, tempfile, types
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import smoke as SM   # synthetic cache + sklearn stand-in
import config as C
import arm_d as AD
import rationales as RT
import eval_real as ER

SM._sklearn_fallback()
DL, DT, V = 32, 16, 512


class StubTrunk:
    grid, dim = (8, 2, 2), DT

    def __init__(self):
        self.module = nn.Module(); self.module.conv = nn.Conv3d(3, DT, (2, 112, 112), (2, 112, 112)); self.module.blocks = nn.ModuleList(nn.Linear(DT, DT) for _ in range(2))
        self.blocks = list(self.module.blocks)

    def tokens(self, x):
        t = self.module.conv(x).flatten(2).transpose(1, 2)   # [B, 8*2*2, DT]
        for b in self.blocks: t = t + torch.tanh(b(t))
        return t


class StubBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(DL, DL) for _ in range(4))
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(DL, 2 * DL), nn.Linear(DL, 2 * DL), nn.Linear(2 * DL, DL)

    def forward(self, x):
        T = x.shape[1]; m = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        a = (q @ k.transpose(1, 2) / DL ** 0.5).masked_fill(m, float("-inf")).softmax(-1) @ v
        x = x + self.o_proj(a)
        return x + self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class StubLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, DL); self.layers = nn.ModuleList(StubBlock() for _ in range(2))

    def get_input_embeddings(self): return self.embed

    def forward(self, inputs_embeds, use_cache=False):
        h = inputs_embeds
        for l in self.layers: h = l(h)
        return types.SimpleNamespace(last_hidden_state=h)


class StubTok:
    eos_id = 1

    def __init__(self): self.w2i, self.i2w = {}, {}

    def encode(self, s):
        out = []
        for w in s.split():
            if w not in self.w2i: self.w2i[w] = 2 + len(self.w2i); self.i2w[self.w2i[w]] = w
            out.append(self.w2i[w])
        return out

    def decode(self, ids): return " ".join(self.i2w.get(i, "?") for i in ids)


def build(a, dev=None):
    torch.manual_seed(0)
    lm = StubLM()
    return AD.ArmD(StubTrunk(), lm, lm.embed.weight.detach(), StubTok(), d_lm=DL, pool=a.pool, n_tokens=a.n_tokens, readout=a.readout, lora_rank=a.lora_rank, trunk_k=a.trunk_k)


def args(**kw):
    d = dict(pool="resampler", n_tokens=8, readout="attn", lora_rank=4, trunk_k=0)
    d.update(kw); return types.SimpleNamespace(**d)


def main():
    S = C.student(); dev = torch.device("cpu"); rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); SM.synth_cache(td / "clips224", rng)
        # --- shapes, all pool modes
        x = torch.randn(3, 3, 16, 224, 224)
        for mode, n, exp in (("resampler", 8, 8), ("resampler", 16, 16), ("avgpool", 196, 196 if False else None), ("none", 0, 32)):
            m = build(args(pool=mode, n_tokens=n or 8)); lg, rk = m.fast(x)
            assert lg.shape == (3, 3) and rk.shape == (3,), (mode, lg.shape)
            if exp: assert m.pool.n_out() == exp
        m = build(args()); m.eval()
        # --- head independent of the text; text CE finite; lambda handled
        tgt, msk = AD.pad_targets(m, ["a white car cuts in -> ALERT", "calm road -> SILENT", "x -> OBSERVE"], dev)
        lg_f, rk_f = m.fast(x); lg_t, rk_t, ce = m.forward_train(x, tgt, msk)
        assert torch.allclose(lg_f, lg_t, atol=1e-5) and torch.allclose(rk_f, rk_t, atol=1e-5) and torch.isfinite(ce), "head must not see the text"
        # --- stage schedule: stage 1 trains no LoRA; stage 2 does; embeddings never
        hp, lp, tp = m.trainable(); assert lp == [] and tp == []
        m.set_stage(2); hp, lp, tp = m.trainable(); assert len(lp) > 0 and tp == [] and not m.emb.weight.requires_grad
        # --- generation path + parsing + latency fields
        m.set_stage(1); texts, dec = m.generate(x[:2], max_new=6); assert len(texts) == 2 and all(isinstance(t, str) for t in texts)
        assert AD.parse_decision("a car brakes -> ALERT") == "ALERT" and AD.parse_decision("no decision") is None
        lat = m.timed(x[:2]); assert {"trunk_ms", "fast_path_ms_incl_trunk", "generate_ms_incl_prefix"} <= set(lat), lat
        # --- training end to end (stub model through arm_d.main): lambda=0 identical with and without rationales; k=0 trunk untouched; k=1 trunk changes
        S_ = S.load_cache(str(td / "clips224"), "train")
        rows = []
        for c in S_:
            stem = Path(c["array"]).stem; y = RT.D.frame_labels(c)
            rows += [dict(stem=stem, e=e, label=int(y[e]), text="a car ahead", hazard="car", source="template", kept=False) for e in range(15, c["frames"], 4) if y[e] >= 0]
        rat = td / "rat.jsonl"; rat.write_text("\n".join(json.dumps(r) for r in rows))
        base = ["--clips224", str(td / "clips224"), "--model-obj", "smoke_d", "--epochs", "2", "--batch", "4", "--per-clip", "2", "--patience", "0", "--n-tokens", "8", "--lora-rank", "4", "--lr-proj", "1e-3"]
        AD.main(base + ["--out", str(td / "o1"), "--name", "lam0_rat", "--lam", "0", "--rationales", str(rat)])
        AD.main(base + ["--out", str(td / "o2"), "--name", "lam0_none", "--lam", "0"])
        s1, s2 = torch.load(td / "o1" / "lam0_rat.pt")["state"], torch.load(td / "o2" / "lam0_none.pt")["state"]
        assert s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1), "lambda=0 must equal the label-only arm"
        AD.main(base + ["--out", str(td / "o3"), "--name", "lam1", "--lam", "1", "--rationales", str(rat), "--hazard-tag"])
        r1 = json.loads((td / "o3" / "lam1.json").read_text()); assert r1["log"][-1]["text_ce"] > 0 and r1["log"][-1]["trunk_unchanged"] is True
        AD.main(base + ["--out", str(td / "o4"), "--name", "s2", "--lam", "1", "--rationales", str(rat), "--stage", "2", "--init", str(td / "o3" / "lam1.pt")])
        assert json.loads((td / "o4" / "s2.json").read_text())["log"][-1]["trunk_unchanged"] is True
        mk = build(args(trunk_k=1)); mk.set_stage(2); h0 = mk.check_trunk()[1]
        opt = torch.optim.SGD([p for p in mk.trunk_module.parameters() if p.requires_grad], lr=0.5); mk.train()
        lg, rk, ce = mk.forward_train(x, tgt, msk); (lg.sum() + ce).backward(); opt.step()
        assert mk.check_trunk()[0] is None and mk.check_trunk()[1] != h0, "k=1 must change the trunk"
        m0 = build(args()); m0.set_stage(2); m0.train(); m0.forward_train(x, tgt, msk)[2].backward()
        assert m0.check_trunk()[0] is True and all(p.grad is None for p in m0.trunk_module.parameters()), "k=0: trunk untouched"
        # --- sampling levers
        cl = [dict(hazard="car")] * 8 + [dict(hazard="bicycle")] * 2
        assert abs(AD.clip_weights(cl, 0.0).sum() - 1) < 1e-9 and AD.clip_weights(cl, 1.0)[-1] > AD.clip_weights(cl, 1.0)[0]
        # --- rationales: filter logic + leak guard
        raw = [dict(stem="train_1_0", e=20, label=2, raw="ACTORS: a white car\nMOTION: cuts in\nDECISION: ALERT\nRATIONALE: white car cuts across our lane very close ahead"),
               dict(stem="train_1_0", e=28, label=0, raw="ACTORS: truck\nMOTION: braking\nDECISION: ALERT\nRATIONALE: truck brakes hard"),
               dict(stem="train_2_0", e=20, label=1, raw="garbage")]
        fr, st = RT.filter_rows(raw); assert [r["kept"] for r in fr] == [True, False, False] and fr[1]["text"].startswith("the road ahead is calm") and fr[0]["hazard"] == "car" and st["overall"] == 0.333, st
        try: RT.filter_rows([dict(stem="val_1_0", e=20, label=0, raw="")]); raise SystemExit("val stem accepted")
        except AssertionError: pass
        man = [dict(clip="vn_a_s1", split="train", usable=1, **{"class": "crash"}, source_video="A", confidence=0.6, hit="car", time_of_day="night", note="car cuts in from the left"),
               dict(clip="vn_b_s1", split="test", usable=1, **{"class": "crash"}, source_video="B", confidence=0.6, hit="car", time_of_day="day", note="x")]
        vr = RT.vn_rows(man, {}); assert {r["clip"] for r in vr} == {"vn_a_s1"} and any(r["tod_tag"] == "night" for r in vr)
        man[0]["source_video"] = "B"
        try: RT.vn_rows(man, {}); raise SystemExit("shared source accepted")
        except AssertionError: pass
        # --- eval_real on synthetic scores
        rs = np.random.default_rng(1); manifest, events, normals, sc_val, sc_test = [], [], [], {}, {}
        def add(i, cls, split, hit, tod, src):
            manifest.append(dict(clip=i, split=split, usable=1, **{"class": cls}, source_video=src, source_kind="drive", hit=hit, time_of_day=tod, confidence=0.6, foreign=0))
        k = 0
        for split in ("train",):
            for hit in ["car"] * 40 + ["truck"] * 30 + ["motorbike"] * 20 + ["bicycle"] * 2: k += 1; add(f"t{k}", "near_miss", split, hit, "day", f"s{k}")
        for hit, n in (("car", 30), ("bicycle", 12), ("pedestrian", 12)):
            for _ in range(n): k += 1; add(f"e{k}", "near_miss", "test", hit, "day", f"v{k % 9}"); events.append(dict(id=f"e{k}", cls="near_miss", source_video=f"v{k % 9}", source_kind="drive"))
        def synth(clip, skill, event):
            t = np.arange(-4.0, 0.001, 0.125) if event else np.arange(-10.0, 0.001, 0.25)
            r = rs.uniform(0, 0.3, len(t)); r = np.where(rs.random(len(t)) < 0.01, 0.95, r)
            if event and rs.random() < skill: r[t > -1.5] = 0.97
            return list(t), list(r)
        for k2 in range(60): normals.append(dict(id=f"n{k2}", cls="normal", source_video=f"nv{k2}", source_kind="drive"))
        allc = events + normals
        sc = {n: {c["id"]: synth(c, s, c["cls"] != "normal") for c in allc} for n, s in (("studentX", 0.5), ("armD", 0.9))}
        thr = {n: ER.fa_thresholds(sc[n], allc)[0] for n in sc}
        hits = {n: {b: ER.recall_hits(sc[n], events, thr[n][b]) for b in ER.BUDGETS} for n in sc}
        sl, meta = ER.build_slices(events, manifest, {}, hits["studentX"][1.0][0])
        assert "bicycle" in " ".join(meta["tail_categories"]) and len(sl["POOLED_TAIL"]) == 24 and len(sl["HEAD (not tail)"]) == 30, (meta["tail_categories"], {k: len(v) for k, v in sl.items()})
        g = np.array([c["source_video"] for c in events]); lo, hi = ER.boot_ci(hits["armD"][1.0][0][sl["POOLED_TAIL"]], g[sl["POOLED_TAIL"]]); assert 0 <= lo <= hi <= 1
        pc = ER.pass_condition(g, hits, sl, "armD"); assert pc["evaluable"] and pc["proposal"] and pc["tail_diff_mean_lo_hi"][0] > 0, pc
        assert ER.verdict(3).startswith("NO CONCLUSION") and ER.verdict(20).startswith("weak") and ER.verdict(50) == "ok"
        rp = ER.replay_stats(sc["armD"], normals, thr["armD"][1.0]); assert rp["hours"] > 0 and rp["burst_s"]["n"] >= 0
        ag = ER.agreement([dict(head=2, text="ALERT", label=2), dict(head=0, text="ALERT", label=0), dict(head=1, text=None, label=1)]); assert ag["parse_rate"] == 2 / 3 and ag["agree_head"] == 0.5
        # --- eval_real select_scores (dev, Nexar only) + dev table on the stub model
        va = dict(nexar=S.load_cache(str(td / "clips224"), "val"), vn=[]); ss = ER.select_scores(m, S, va, dev); assert set(ss) == set(C.SCORES)
        raw = AD.raw_scores(m, S, va["nexar"], dev, stride_normal=1); dt = ER.dev_table(raw, va["nexar"], dev, "alert"); assert "mAP" in dt and "three_class" in dt
    print("SMOKE_D OK")


if __name__ == "__main__":
    main()
