"""D-noLM control for arm D: SAME R3h trunk, SAME resampler(64) + MLP projector, SAME attention readout / alert head, SAME clips, labels, losses and schedule, but the language
model is NOT used. Mode (env NOLM_MODE):
  none : h = the projected vision tokens + the (frozen-embedding) prompt tokens, straight into the readout (no sequence model at all). Trainable = projector + readout only.
  tiny : one TransformerEncoderLayer(d=960, 8 heads, ff 1920, pre-norm) between the projector and the readout = ~7.4 M trainable parameters, about the size of arm D's LoRA (8.7 M),
         so any gain of D over this control is not "more trainable parameters".
Used through arm_d.py train --model-obj arm_d_nolm --lam 0 ... (the smoke hook) and scored with nolm_eval.py.
"""
import os
import types

import torch
import torch.nn as nn

import arm_d as AD


def build(a, dev):
    trunk = AD.R3Trunk(a.r3_ckpt, a.code_dir, dev)
    lm, hw, tok = AD.load_smol_text(a.lm, dev)     # only the (frozen) token embeddings of the prompt are used; the transformer layers are never called
    m = AD.ArmD(trunk, lm, hw, tok, pool=a.pool, n_tokens=a.n_tokens, readout=a.readout, lora_rank=0, trunk_k=a.trunk_k).to(dev)
    mode = os.environ.get("NOLM_MODE", "none")
    m.tiny = nn.TransformerEncoderLayer(960, 8, 1920, dropout=0.0, batch_first=True, norm_first=True).to(dev) if mode == "tiny" else None
    m.nolm_mode = mode

    def lm_states(self, emb):
        h = emb.float()
        return self.tiny(h) if self.tiny is not None else h

    def trainable(self):
        hp, lp, tp = AD.ArmD.trainable(self)
        return hp + (list(self.tiny.parameters()) if self.tiny is not None else []), lp, tp

    m.lm_states = types.MethodType(lm_states, m)
    m.trainable = types.MethodType(trainable, m)
    return m
