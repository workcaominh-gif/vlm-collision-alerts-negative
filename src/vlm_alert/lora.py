"""Minimal own LoRA (peft is not installed on the box): wraps the attention (q,k,v,o) and MLP (gate,up,down) nn.Linear layers of the SmolLM2 language model.
y = W x + (alpha / r) * B(A(x)); W frozen (bf16), A, B fp32. B starts at 0 so the model starts identical to the base."""
import math
import torch
import torch.nn as nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(x.dtype)


def apply_lora(module, r=16, alpha=32, targets=TARGETS):
    """Replace target Linear layers in place; freeze everything else of `module`. Returns the list of LoRA parameters."""
    for p in module.parameters():
        p.requires_grad = False
    n = 0
    for name, child in list(module.named_modules()):
        for cn, c in list(child.named_children()):
            if isinstance(c, nn.Linear) and cn in targets:
                setattr(child, cn, LoRALinear(c, r, alpha).to(c.weight.device)); n += 1
    ps = [p for m in module.modules() if isinstance(m, LoRALinear) for p in (m.A, m.B)]
    return ps, n


def lora_state(module):
    return {k: v.detach().cpu() for k, v in module.state_dict().items() if k.endswith(".A") or k.endswith(".B")}
