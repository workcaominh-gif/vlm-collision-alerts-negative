# Arm R: a small VLM that writes the reason for a hot spot (BADAS-Reason in our setting)
Research and decisions: `docs/badas_reasoning_notes_2026-12-04.md`. Nothing here was run on a GPU; everything marked U is unverified.

## Design
- Eyes: kd_vn ViT-S trunk (`--trunk-ckpt`, frozen, hash-checked) + ITS OWN analytic heat map (`edge/export/heat.py candidate_maps`, same as the app). The culprit-heat retrain is a plain Student state dict with the same heat layer, so `TRUNK=...` is the only change.
- Heat goes INTO the reasoner (`r_model.HeatFuse`): heat-weighted pooling -> a "hot" token (+ peak-cell x,y) and a context token; plus a heat channel added to every trunk token before the 64-query resampler. No pixel overlay by default (BADAS's own ablation: overlays hurt, 0.628 vs 0.612 val loss). Ablation `--no-heat` = same model without any heat signal.
- LM = SmolLM2-360M (text model of HuggingFaceTB/SmolVLM2-500M-Video-Instruct, as arm D) + own LoRA r16 (alpha 32) on q,k,v,o,gate,up,down; resampler/projector/fuse trained; loss = CE on target tokens only; embeddings never trained.
- Output (EN only, parseable, ~35-60 tokens): `HAZARD: car | WHERE: left near | ACTION: crossing | REASON: <=20 words | ADVICE: brake`. Language = English because every VN label note / hazard note is English (0 of 2061 manifest notes contain Vietnamese characters); a VN REASON would need a translation pass (not done).
- Generation only when the FCW risk >= warn; the FCW score stays the cheap path. Training also contains `none/keep` windows so the model can say "nothing" if it is run on a calm window.
- Data (VN only for v1): train = manifest split train, events with a hazard_label (conf >= 0.5, 518 clips) x 4 windows (impact -2.0/-1.5/-1.0/-0.5 s; ADVICE brake if <= 1.5 s else slow) + up to 300 normals (keep). val/test = the manifest's val/test splits (disjoint source videos, asserted). Nexar is NOT used: no HF token and no 7 GB upload on box 2. The 454 Nexar videos on the local disk (`nexar_train_dl/train`, 7.3 GB) would be an optional v2 after the culprit labels for Nexar exist.
- REASON source: teacher (Qwen2.5-VL-7B-Instruct, apache-2.0, on VN TRAIN windows, culprit box drawn, conditioned on class/action/side, T=0.8, one sentence) with the consistency filter in `teacher.py clean` (names the labelled class, motion word, 6-20 words, no echo, a sentence kept at most 3 times); else the cleaned manifest note (drops "box 3 at t1", "segment", "tile" clauses); else a template. Measured on the train notes without teacher (printed by build_data): 1018 clips -> 469 distinct reasons (0.46 per clip), top sentence 36% of clips (generic normal-clip notes -> template).
- Eval (VN val, then test once): parse rate; accuracy for hazard / action / side / where / advice / is-hazard vs the labels with majority baselines; grounding = named class vs culprit class, heat peak inside the culprit box, predicted side vs the side of the heat peak; text = distinct ratio, length, over-20-words, copied-from-train; 20-clip sheet (frame | heat overlay + culprit box | GT / generated text); latency (batch 1, 4090).

## Files
`common.py` format/parser/geometry/diversity | `build_data.py` samples from labels | `teacher.py` gen+clean | `r_cache.py` decode needed clips | `r_model.py` ArmR + real trunk loader | `r_train.py` | `r_evaluate.py` + `eval_text.py` | `r_smoke.py` | `run_box.sh`. (r_* names avoid clashes with vlm_alert/train.py, model.py, evaluate.py.)
Reused from `eval/fcw/vlm_alert`: `arm_d.TokenPool/tensors_hash/HFTok/load_smol_text`, `lora.apply_lora`, `rationales.hazard_of/MOTION_WORDS/TOLD/clip_words`, stubs in `smoke_d`.
Smoke (Mac, py3.10 with torch): `/opt/homebrew/bin/python3.10 eval/fcw/reason/r_smoke.py` -> `SMOKE_R OK`.

## Box (RTX 4090 <= $0.56/h, ./work, no HF token) - files to upload
| Mac path | box path | size |
|---|---|---|
| repo subset: `eval/fcw/{fcw_student.py,vn_finetune.py,fcw_ssl.py,vlm_alert/,reason/}`, `edge/export/heat.py` (git archive of branch feat/fcw-reasoning) | ./work/repo | ~0.4 MB |
| ./data/models/student_vits_kd_vn.pt | ./work/data/ckpt/ | 87,582,851 B |
| ./data/vn-finetune/{manifest.jsonl, train/} (all 2061 clips; only the needed ones are decoded) | ./work/data/vn/vn-finetune/ | 1.3 MB + 2.4 GB |
| ./eval/results/fcw/hazard_label/out/*.jsonl | ./work/data/hazard_label/ | 272 KB |
| culprits.json (from a sibling worktree merge_labels.py; NOT READY at time of writing) | ./work/data/culprits.json | U |
Downloaded on the box (public, no token): `Qwen/Qwen2.5-VL-7B-Instruct` (~16.6 GB bf16, per the 12-02 note), `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (text model only used; ~1 GB U), VideoMAEv2 `modeling_finetune.py` (GitHub raw), pip packages. Disk need ~30 GB U.

## GPU estimate (U, nothing measured)
cache decode 10 min (CPU) | teacher <= 40 min cap (~1660 windows x 8 frames, 7B bf16; D2 numbers not re-read) | train heat 10-15 min | train no-heat 10-15 min | eval 2 x 5 min | model download 10 min => about 1.5-2 h, so ~$0.85-1.1 at $0.56/h. Phone: not measured; a 360M LM + 66 visual tokens means about 100 prefix tokens + ~50 generated tokens; on a phone that is seconds, not real time (U) - hence "only when risk >= warn".

## Known weaknesses
WHERE needs culprits.json (else `unknown`; the metric skips unknown). Reasons from manifest notes describe the crash outcome ("fills frame at our bonnet") and can contradict the window (the 2 s-before windows do not show it); the teacher text is the fix, so judge arm R only on teacher-text runs. The heat peak for kd_vn is not always on the culprit (that is what the culprit-heat retrain fixes); `heat_peak_in_culprit_box` reports it.
