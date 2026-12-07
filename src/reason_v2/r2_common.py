"""Reasoning v2 (pixel VLM) shared pieces: v1 format/parser re-used, frame-time mapping, image prep (box + crop), prompt, answer-only label mask.
v1 modules live in ../reason (common.py = format + parser + geometry, eval_text.py = metrics); they are imported, not copied, so the metrics stay identical to v1."""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reason"))      # v1 `common` / `eval_text`
import common as K                                    # noqa: E402  (v1)
import eval_text as ET                                # noqa: E402  (v1)

MODELS = dict(
    qwen3vl=dict(id="Qwen/Qwen3-VL-4B-Instruct", cls="Qwen3VLForConditionalGeneration", skip=["visual", "lm_head"]),
    smolvlm2=dict(id="HuggingFaceTB/SmolVLM2-2.2B-Instruct", cls="AutoModelForImageTextToText", skip=["vision_model", "connector", "lm_head"]),
)
# LoRA only on the language model's linear layers (vision tower + merger stay frozen). Full-match regex for peft.
LORA_RE = r".*(language_model|text_model)\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"

N_FRAMES = 6            # frames per sample, taken from the 16-frame (2 s at 8 fps) window that v1 used
WINDOW = K.FRAMES       # 16
FPS_CACHE = 8           # v1 cache rate

PROMPT_HEAD = ("You are a dashcam safety assistant. The first {n} images are consecutive frames from the car's front camera, oldest first, about 0.4 s apart. {mark} "
               "Name the road user that is about to endanger our car and explain why. Answer on ONE line in exactly this format:\n"
               "HAZARD: <car|truck|motorbike|bus|bicycle|pedestrian|animal|other|none> | WHERE: <left|centre|right> <near|far> (or unknown, or none) | "
               "ACTION: <cut_in|crossing|braking_ahead|oncoming|merging|door|other|none> | REASON: <one sentence, at most 20 words> | ADVICE: <brake|slow|keep>")
MARK_TXT = dict(
    both="A red box in the last frame marks the suspected hazard; the final image is a close-up of it.",
    box="A red box in the last frame marks the suspected hazard.",
    crop="The final image is a close-up of the suspected hazard.",
    none="No object is marked.",
)


def prompt_text(n_frames, has_box, has_crop):
    key = "both" if has_box and has_crop else "box" if has_box else "crop" if has_crop else "none"
    return PROMPT_HEAD.format(n=n_frames, mark=MARK_TXT[key])


# ----------------------------------------------------------------------------- frame-time mapping (reproduces fcw_student.decode_rgb / vn_finetune.vn_rows without decoding)
def v1_cache_frames(m):
    """manifest row -> (last video frame, sorted video-frame list v1 cached at 8 fps). cache index j <-> video frame want[j]. Events: 40 frames ending at the impact; normals: 32 ending at the clip end."""
    event = m["class"] != "normal"; fps = float(m["fps"]); total = int(m["frames"])
    last = total - 1 if not event else max(0, min(total - 1, int(round(float(m["event_time"]) * fps))))
    n = 40 if event else 32
    want = sorted({int(round(last - k * fps / FPS_CACHE)) for k in range(n) if last - k * fps / FPS_CACHE >= 0})
    return last, want



def sample_frames(m, s, n=N_FRAMES):
    """manifest row + v1 sample row -> list of n video-frame indices (time-ordered, evenly spread over the 16-cache-frame window that ends at the v1 window end), or None if v1 would have dropped the clip (<16 cached frames)."""
    last, want = v1_cache_frames(m)
    if len(want) < WINDOW: return None
    e = K.end_frame(dict(frames=len(want)), s)
    js = [max(0, e - WINDOW + 1 + round(i * (WINDOW - 1) / (n - 1))) for i in range(n)]
    return [want[min(j, len(want) - 1)] for j in js]


# ----------------------------------------------------------------------------- images
def fit_side(im, side):
    """PIL image -> long side == side (never upscaled beyond the original)."""
    from PIL import Image
    w, h = im.size; sc = min(1.0, side / max(w, h))
    return im if sc == 1.0 else im.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.BICUBIC)


def draw_box(im, box, colour=(255, 40, 40)):
    """thin rectangle on a copy; box is normalised (x1,y1,x2,y2). Width 2 px at >=448 px, else 1."""
    from PIL import ImageDraw
    im = im.copy(); w, h = im.size; x1, y1, x2, y2 = [min(max(float(v), 0.0), 1.0) for v in box]
    ImageDraw.Draw(im).rectangle([x1 * (w - 1), y1 * (h - 1), x2 * (w - 1), y2 * (h - 1)], outline=colour, width=2 if max(w, h) >= 448 else 1)
    return im


def crop_box(im, box, pad=0.2, side=224, min_px=48):
    """close-up of the culprit: box grown by `pad`, at least min_px, long side resized to `side`."""
    w, h = im.size; x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 * w, (y1 + y2) / 2 * h; bw, bh = max((x2 - x1) * w * (1 + 2 * pad), min_px), max((y2 - y1) * h * (1 + 2 * pad), min_px)
    l, t, r, b = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2)), min(w, int(cx + bw / 2)), min(h, int(cy + bh / 2))
    return fit_side(im.crop((l, t, max(r, l + 1), max(b, t + 1))), side)


def load_images(row, root, mark="both", img_side=448, drop_mark=False):
    """-> (list of PIL RGB images [frames..., crop?], has_box, has_crop). Box is drawn on the LAST frame only; crop is an extra last image."""
    from PIL import Image
    root = Path(root); ims = [fit_side(Image.open(root / p).convert("RGB"), img_side) for p in row["frames"]]
    box = row.get("box"); use = box is not None and not drop_mark and mark != "none"
    has_box = use and mark in ("box", "both"); has_crop = use and mark in ("crop", "both") and bool(row.get("crop"))
    if has_box: ims[-1] = draw_box(ims[-1], box)
    if has_crop: ims.append(fit_side(Image.open(root / row["crop"]).convert("RGB"), 224))
    return ims, bool(has_box), bool(has_crop)


# ----------------------------------------------------------------------------- answers
def canon(text):
    """lenient normaliser (zero-shot baseline, any drift): strips markdown/code fences, joins one-field-per-line answers with ' | ', upper-cases field names, so K.parse judges the content. No-op on canonical text."""
    t = re.sub(r"[`*]", "", text or "").strip()
    m = re.search(r"HAZARD\s*:.*", t, re.S | re.I); t = m.group(0) if m else t
    t = re.sub(r"\s*\|?\s*\n+\s*\|?\s*(?=(?:WHERE|ACTION|REASON|ADVICE)\s*:)", " | ", t, flags=re.I)
    t = re.sub(r"\s*\n+\s*", " ", t)
    t = re.sub(r"\b(HAZARD|WHERE|ACTION|REASON|ADVICE)\s*:", lambda g: g.group(1).upper() + ":", t, flags=re.I)
    return t.strip()


def make_labels(input_ids, attention_mask, answer_ids):
    """Loss only on answer tokens. input_ids/attention_mask: LongTensor [B,T] RIGHT-padded; answer_ids: list (per row) of the token ids of `answer + eos`.
    The answer must be the exact tail of each row's un-padded ids (checked). Returns labels [B,T] with -100 everywhere except the answer."""
    import torch
    lab = torch.full_like(input_ids, -100)
    for b in range(input_ids.shape[0]):
        n = int(attention_mask[b].sum()); a = list(answer_ids[b])
        assert n >= len(a) and input_ids[b, n - len(a):n].tolist() == a, "answer tokens are not the tail of the sequence (tokenisation boundary changed)"
        lab[b, n - len(a):n] = input_ids[b, n - len(a):n]
    return lab


def target_with_eos(tok, text):
    return text + tok.eos_token


def answer_token_ids(tok, text):
    return tok(target_with_eos(tok, text), add_special_tokens=False)["input_ids"]


def chat_prompt(processor, n_images, prompt):
    msgs = [dict(role="user", content=[dict(type="image")] * n_images + [dict(type="text", text=prompt)])]
    return processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def encode_train(processor, rows, root, mark="both", img_side=448, mark_dropout=0.0, rng=None):
    """rows -> model inputs (right-padded) incl. labels masked to the answer tokens."""
    import torch
    texts, imgs, ans = [], [], []
    for r in rows:
        drop = bool(rng is not None and mark_dropout and rng.random() < mark_dropout)
        ims, hb, hc = load_images(r, root, mark, img_side, drop)
        texts.append(chat_prompt(processor, len(ims), prompt_text(len(r["frames"]), hb, hc)) + target_with_eos(processor.tokenizer, r["text"])); imgs.append(ims)
        ans.append(answer_token_ids(processor.tokenizer, r["text"]))
    processor.tokenizer.padding_side = "right"
    enc = processor(text=texts, images=imgs, return_tensors="pt", padding=True)
    enc["labels"] = make_labels(enc["input_ids"], enc["attention_mask"], ans)
    return enc


def encode_gen(processor, rows, root, mark="both", img_side=448):
    texts, imgs = [], []
    for r in rows:
        ims, hb, hc = load_images(r, root, mark, img_side)
        texts.append(chat_prompt(processor, len(ims), prompt_text(len(r["frames"]), hb, hc))); imgs.append(ims)
    processor.tokenizer.padding_side = "left"
    return processor(text=texts, images=imgs, return_tensors="pt", padding=True)
