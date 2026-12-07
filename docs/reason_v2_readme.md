# Reasoning v2: pixel VLM (BADAS-Reason recipe at our scale)
Nothing here was run on a GPU. Smoke (Mac, tiny random Qwen3-VL): `python smoke_r2.py` -> `SMOKE_R2 OK`; unit tests: `python test_r2.py` -> `TESTS OK`. Venv used: torch 2.5.1, transformers 4.57.1, peft 0.17.1, huggingface_hub 0.36.2 (CPU).

Design: Qwen3-VL-4B-Instruct sees 6 real frames (2 s window, ~0.375 s apart, original mp4 pixels, stored at long side 640, fed at `--img-side` 448) + the culprit box drawn on the last frame + a 224 px close-up of the culprit (flag `--mark box|crop|both|none`).
QLoRA r16/alpha 32 (NF4, bf16 compute) on the language-model linears only, loss on the answer tokens only, same one-line `HAZARD|WHERE|ACTION|REASON|ADVICE` target and same train/val/test rows as v1 (copied in `v1_samples/`), v1 metrics code (`../reason/eval_text.py`).
Caveat: box/crop come from the culprit labels (val/test too), so scores are "explain the marked culprit". `--mark none` at eval shows the no-hint number (train with `--mark-dropout 0.3` if that matters).

Build the frame pack on the Mac (local disk mounted), then upload:
    for s in train val test; do f=samples_$s.jsonl; [ $s = train ] && f=samples_train_teacher.jsonl
      python r2_data.py --samples v1_samples/$f --split $s --video-root "./data/vn-finetune" --out ./tmp/r2pack; done
    tar -C ./tmp/r2pack -cf frames_v2.tar . && rclone copy frames_v2.tar remote:data/reason2/
Box: `STAGE=all bash box_run.sh` (or single stages). Files: r2_common (prompt, frame mapping, box/crop, loss mask, canon), r2_data, r2_model, r2_train, r2_eval, r2_report, box_run.sh, test_r2.py, smoke_r2.py.
