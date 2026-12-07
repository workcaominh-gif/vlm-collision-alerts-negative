"""Model loading for v2: Qwen3-VL-4B-Instruct (QLoRA r16, NF4 + bf16 compute) or the SmolVLM2-2.2B fallback; CPU fp32 path for the tiny smoke model."""
import torch
import r2_common as C


def load(model_id, family="qwen3vl", quant=True, adapter=None, trainable=False, lora_r=16, lora_alpha=32, lora_dropout=0.05, grad_ckpt=True, device="cuda"):
    """-> (model, processor). quant=False loads fp32/bf16 unquantised (smoke / CPU)."""
    import transformers
    from transformers import AutoProcessor
    fam = C.MODELS[family]; cls = getattr(transformers, fam["cls"]); kw = {}
    if quant:
        from transformers import BitsAndBytesConfig
        kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True, llm_int8_skip_modules=fam["skip"]),
                  torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    else:
        kw = dict(torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16)
    model = cls.from_pretrained(model_id, **kw)
    if not quant: model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    if processor.tokenizer.pad_token is None: processor.tokenizer.pad_token = processor.tokenizer.eos_token
    from peft import LoraConfig, PeftModel, get_peft_model
    if trainable:
        if grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)); model.enable_input_require_grads()
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=C.LORA_RE, task_type="CAUSAL_LM"))
    elif adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model, processor


def trainable_report(model):
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad); tot = sum(p.numel() for p in model.parameters())
    return dict(trainable_M=round(tr / 1e6, 2), total_M=round(tot / 1e6, 1))


@torch.no_grad()
def generate(model, processor, rows, root, mark="both", img_side=448, bs=8, max_new=90, device="cuda"):
    """greedy, batched with left padding. -> list of generated strings (prompt stripped)."""
    model.eval(); outs = []
    try: model.config.use_cache = True
    except Exception: pass
    for b in range(0, len(rows), bs):
        enc = C.encode_gen(processor, rows[b:b + bs], root, mark, img_side).to(device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=processor.tokenizer.pad_token_id)
        outs += processor.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]
