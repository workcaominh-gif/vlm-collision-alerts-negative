# Plan: VLM vision tower + VLAlert-style alert head vs R3 (2026-12-02)

Owner request: take a VLM, strip the language part, train it like VLAlert so it decides when to alert, compare it with our ViT-S "R3", on Nexar, on another GPU.
Code: `eval/fcw/vlm_alert/` (README has the commands). Labels: V = verified on the web or in the repo on 2026-12-02, U = UNVERIFIED (from memory or inferred, check on the box).
Nothing below was run on a GPU. All times and dollars are estimates.

## a. What VLAlert does

Source: arXiv 2609.08130, "Observe Before You Alert: Adaptive Driver Alerting with Vision-Language Models" (Wang, Li, Zhou; submitted 8 Sep 2026, CoRL 2026) - abstract page and HTML full text read today (V). Our earlier notes: `docs/vla_fcw_research_2026-12-01.md`.

- Policy: at each 1 Hz tick choose SILENT, OBSERVE (defer an uncertain warning and change the next observation window) or ALERT. Each tick sees an 8-frame window; the window is action-conditioned (wide and sparse after SILENT, medium dual-resolution after OBSERVE, dense and short after ALERT) (V).
- Tick labels (Eq. 4): ALERT = the 5 s before the event (L_a = 5 s); OBSERVE = from the risk-cue onset to the start of ALERT; SILENT = before the onset and all negative clips; ticks at or after the event discarded. Sources with no usable onset (DAD) have zero OBSERVE ticks. Training OBSERVE ticks: 4,152 in all, of which Nexar only 98 (V). How the onset is obtained for Nexar is not stated in what I read (U).
- Model: Qwen3-VL-4B writes structured belief spans (LoRA r64); hidden states of the last 4 layers (10,240-d per frame) feed a DangerHead (MLP + attention pool, frame- and clip-level BCE) and a PolicyHead (2-layer transformer, 4 heads, d 256, takes the previous action). The language model is the evidence generator, which is what the maintainer wants us to remove (V).
- Training (App. C): (1) belief-format SFT, ~60 GPU-h; (2) cached heads: DangerHead then frozen, PolicyHead with class-balanced CE + transition regulariser, 40 epochs; (3) closed-loop refinement of the PolicyHead only, teacher forcing -> scheduled sampling -> full rollout. Total in the order of 80 GPU-h (V). A rule FSM (jump threshold 0.60, 2-tick confirmation, 3 s refractory) is in our earlier notes (not re-read today, U).
- Data: VLAlert-Bench from Nexar Collision (1,500 train / 667 val clips), DoTA, DAD, DADA-2000; 6,406 train clips, 80,221 ticks. Held-out: ADAS-TO-Critic (221 clips), ACCIDENT (2,211 clips) (V).
- Metrics: DAUS = (mAP@TTA x video recall x tick precision x min(mTTA/L_alert,1))^(1/4); AP_tick, F1_t, balanced accuracy, mTTA@2s/@4s; one operating threshold. Results vs Open-BADAS: AUROC 0.689 vs 0.610, AP_tick 0.195 vs 0.176, DAUS 0.488 vs 0.475 (V). No false alerts per hour; code not linked from the abstract page (V; an HF repo `AsianPlayer/VLAlert` is in our earlier notes, not opened, U).
- Not verified: exact SFT prompt format, the value of L_alert in DAUS, whether "Nexar Collision" there is the same split as Kaggle's.

What we copy: the 3-state per-tick output, the cached-feature head training (stage 2) with class-balanced CE, a causal policy over per-frame vectors. What we do not copy: belief text, the LLM, the action-conditioned sampler, scheduled sampling (stage 3 would need a rollout of the sampler; listed as follow-up).

## b. Candidate VLM vision towers (language model removed)

Ids, licences and total parameters from `https://huggingface.co/api/models/<id>` today (V). Tower sizes: V where derived from a fetched config, otherwise U.

| model (HF id) | total params (V) | vision tower | input / tokens | licence (V) | video handling |
|---|---|---|---|---|---|
| `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` | 256.5M | SigLIP-base-patch16-512 (card link), hidden 768, image 512, patch 16 (V); about 93M (U) | 512 px native, any multiple of 16 works (U) | apache-2.0 | trained on video (33% of data); frames passed to the image tower |
| `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | 507.5M | same SigLIP-base as 256M (hidden 768, 512 px, patch 16, V; about 93M, U) | same; pixel-shuffle x4 in the connector (V) | apache-2.0 | video-trained, 1.8 GB GPU RAM for video inference (card) |
| `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 2.247B | patch 14, 384 px, 27 layers (V) -> SigLIP-so400m-class, about 400M (U) | 384 px, 729 tokens | apache-2.0 | video-trained |
| `OpenGVLab/InternVL3-1B` | 938M | InternViT-300M: 24 layers, hidden 1024, 448 px, patch 14 (V); about 300M (computed, U) | 448 px, 1,024 tokens, 256 after downsample | apache-2.0 tag (card also names a Qwen licence) | image tower; custom code needed (`trust_remote_code`) |
| `OpenGVLab/InternVL2_5-1B` | 938M | InternViT-300M (U) | 448 px | mit | image; custom code |
| `Qwen/Qwen2.5-VL-3B-Instruct` | 3.755B | 32 layers, hidden 1280, window attention, temporal patch 2 (V); about 670M (U) | dynamic resolution | qwen-research (non-commercial: bad for an app) | native video (temporal patch 2) |
| `Qwen/Qwen2-VL-2B-Instruct` | 2.209B | about 675M (U) | dynamic | apache-2.0 | native video |
| `google/paligemma2-3b-pt-224` | 3.032B | SigLIP-so400m (U), about 400M | 224 px, 256 tokens | gemma, gated: manual approval | none |
| `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` | 894M | SigLIP-so400m-384 (U), about 400M | 384 px | apache-2.0 | video-trained (U) |
| `microsoft/Florence-2-base` | 232M | DaViT (U), about 90M | 768 px | mit | none; custom code |

I could open every id above. None failed. I did not open the SigLIP / InternViT standalone repos.

## c. Recommendation

- Primary: SmolVLM2-500M-Video-Instruct vision tower (SigLIP-base, ~93M U), apache-2.0, no remote code, video-trained, plain `AutoModelForImageTextToText` loading, `model.model.vision_model` gives per-patch tokens. It is the smallest tower that comes from a model trained on video-text data. (256M shares the same tower size, so it adds nothing as a comparison; skip.)
- Fallback: SmolVLM2-2.2B tower (so400m-class, ~400M U): same loader, same code path (`MODEL=... RES=384`), so it costs nothing to try if the primary underperforms; it also tells us whether tower size matters. Not recommended: Qwen2.5-VL-3B (licence), PaliGemma2 (gated, no video), InternVL (remote code, per coordinator decision).
- Honest framing: a fair fight in size is impossible. R3 is 22M parameters; the primary tower is ~4x that (~93M, U), the fallback ~18x. So the comparison is: accuracy (mAP, recall at fixed false alerts per hour, lead) against compute and latency, with parameters stated in every row. A second axis: the VLM tower is frozen, R3 is fully fine-tuned, so this is also frozen-generic-features vs end-to-end-tuned; stage 2 (LoRA) narrows that and is not in the budget.
- Phone feasibility (U, to measure): the SigLIP-base tower at 224 px is ~34 GFLOPs per frame (2 x 86M x 196 tokens, analytic) and per tick the head sees cached tokens, so streaming costs one new frame per tick at 8 fps; R3 runs ~16 frames x 196/2 tubelet tokens per window each time (~60 GFLOPs analytic, U). Per tick the two are in the same order of magnitude; the VLM tower is not obviously unphonable but is 4x the weights (Core ML fp16 ~190 MB vs ~45 MB). The 2.2B fallback tower (so400m, ~0.4B) is not phone-viable.

## d. Model and labels

Pipeline (implemented):
1. `extract.py`: frames of the existing clips224 cache (16+ frames at 8 fps, 224 px squashed; same pixels as R3; `--res 448` bicubic upsamples) -> tower `last_hidden_state` -> mean token + 4x4 average-pooled grid = 17 tokens x 768 fp16 per frame. Tower frozen, bf16, resumable per clip, model id loaded strictly (raises on failure).
2. `model.py` `AlertHead` (~2 M params at d 256, 2 layers): per-frame attentive pooling over the 17 tokens (learned query, MHA) -> banded causal transformer (a frame attends to itself and the previous 15 frames, learned bias per frame distance) -> LayerNorm -> 3-class logits + one risk logit per frame. Because it is banded-causal, the output at tick e depends only on frames e-15..e: the same receptive field as R3's window, and exactly what a streaming app would compute. `evaluate.py` re-runs prefixes of clips and reports the largest difference to the full pass (`causal_check_max_abs_diff`, must be ~0; the smoke test asserts < 1e-4).
3. Labels: reuse of the repo's Nexar rules (`fcw_student.train_rows/_plan`: positives = the 5 s ending at the collision from `time_of_event`; normals = 2 windows of 5 s per normal video; `time_of_alert` kept as `alert` relative to the collision). Per frame, t = seconds to the collision:
   - ALERT: -alert_window <= t < 0 (default 1.5 s = `fcw_student.WINDOW`, R3's positive window; `--alert-window 5` gives VLAlert's).
   - OBSERVE: from Nexar's `time_of_alert` (human "danger visible", when it is earlier than the ALERT start, never earlier than -4 s; otherwise -2.5 s = `fcw_student.SAFE`) up to the ALERT start.
   - SILENT: all frames of normal clips; crash clips earlier than 1 s before the OBSERVE start. The 1 s gap is ignored (same idea as `FCW_ALERT_GAP`).
   - Frames before index 15 are never supervised (R3 only scores full 16-frame windows).
   Choice made with the coordinator: the OBSERVE definition is ours, not VLAlert's (U for theirs).
4. Loss: class-weighted CE (weights (n/(3 n_c))^0.5, normalised), + BCE of a separate binary risk head (R3's target: ALERT = 1, SILENT = 0, OBSERVE and gap ignored), + optional pairwise ranking between ALERT frames and the hardest normal frames (`--rank-w`, default 0). AdamW 1e-3, cosine, 30 epochs, batch 32 clips, grad clip 5, input-token dropout 0.1. All hyper-parameters are our defaults, not taken from a paper (U): VLAlert's own head used lr 5e-4, batch 128, 40 epochs on a different input.
5. Score for mAP: `alert` = P(ALERT) (default), `risk` = sigmoid of the risk head, `alert+observe` = P(ALERT) + 0.5 P(OBSERVE). `train.py` evaluates all three on dev (val split) every epoch and locks the best (epoch, variant) into the checkpoint; `evaluate.py` refuses unlocked checkpoints. The official test is only read by `evaluate.py --test`, through `fcw_student.official` and Nexar's `solution.csv`, with `fcw_student.score_windows` swapped for a lookup of our per-frame score at the clip's last frame (the same frame R3 is scored at).
6. Not implemented: LoRA on the tower (stage 2), first LLM layers, the action-conditioned sampler, stage-3 scheduled sampling, an FSM on top. Evaluate with the app-faithful replay later if the head is worth keeping.

## e. Data

- Nexar Dashcam Collision Prediction, HF dataset `nexar-ai/nexar_collision_prediction` (patterns `train/**`, `test-public/**`, `test-private/**`, `*.csv`), pulled with an HF token to `./work/nexar` (Colab) or `./work/ramp/nexar` (Taiwan box). About 25 GB train + 6 GB test (`eval/fcw/zoo_kd_colab_cells.md`). Not on Drive and not documented on local disk (local disk is not mounted today).
- Split: `eval/results/fcw/split.json` in the repo (1,500 ids: 1,050 train / 150 val / 300 own test); also expected at `remote:data/split.json`. Dev = `val`; the official test is `test-public` + `test-private` (1,344 clips, `solution.csv` with Usage/group).
- The frame cache `clips224` (`{split}_{id}_{index}.npy` uint8 [F,224,224,3] + `.json` with times, label, alert) is built by `fcw_student.build_cache` (called by `vn_finetune.py cache` and by `run_box.sh cache224`). It is never stored on Drive in the docs I found; it was rebuilt on every Colab/box run (10-15 min per `vn_finetune_colab_cells.md`). So: Drive paths the box needs = `data/split.json` (optional, repo copy works) and a scoped rclone token for writing `data/vlm_alert/`. No Drive path holds Nexar video or the cache.
- Never touched: VN holdout/test, VN data at all (this experiment is Nexar only; R3's VN fine-tuning means R3 and the VLM head are compared on Nexar, where R3's numbers are 0.907/0.900 for public/private mAP).

## f. Compute and cost (one RTX 4090 at <= $0.70/h) - estimates, unmeasured

Frames to encode: train ~63k (525 crash x 40 + 1,050 normal windows x 40; U, from 1,050 train ids), val ~9k, official test 1,344 x 24 = 32k; ~104k frames, ~16 GB of uint8 reads from the clips224 cache.

| step | time | note |
|---|---|---|
| box setup + pip + rclone | 10 min | |
| Nexar download (31 GB) | 10-20 min | depends on the host's bandwidth |
| clips224 build (2,400 videos, 8 CPU workers) | 15-30 min | CPU bound; the Colab docs say 10-15 min; box CPU count unknown (U) |
| probe (2 clips) | 2 min | gate: tower loads, finite features |
| extract, primary (SigLIP-base, 224 px, bf16) | 10-15 min | 34 GFLOPs/frame x 104k = 3.5 PFLOP; the disk read is the limit; U until `frames_per_s` is read from `feat_meta.json` |
| train head (30 epochs, 1,575 clips x 40 frames) | 3-6 min | features ~2.7 GB, fits RAM |
| dev eval + push | 2 min | |
| official test, once | 1 min | |
| total | ~1.2-1.7 h | ~$0.85-1.20 at $0.70/h; target <= $1.5: fits |

Fallback tower at 384 px (so400m, 729 tokens): ~0.6 TFLOP/frame -> ~25-40 min extraction, total ~2 h (~$1.40): fits only if the data steps are fast; run it only if the primary dev result warrants.
Stage 2 (LoRA on the tower, 3 epochs of ~60k frames with backward) ~1-1.5 h extra: not in the $1.5 budget; needs a new decision.
Savings: if a previous box left clips224 on a disk, steps data and cache224 vanish (~40-60 min, ~$0.5).

## g. Evaluation table (template; fill from `eval_dev.json`, `eval_test.json`; R3 row from existing results)

| | R3 (ViT-S, 22M) | VLM-vision head (primary) | VLM-vision head (fallback) |
|---|---|---|---|
| params: tower / head | 22M / (probe) | ~93M (U) / ~2M | ~400M (U) / ~2M |
| input | 16 frames, 8 fps, 224 px | same cache; tower 224 px | 384 px or 224 |
| trained how | full fine-tune + VN + KD | tower frozen, head only | same |
| Nexar test mAP public / private (official) | 0.907 / 0.900 | | |
| official all AP / AUC, recall at 5% FA | | | |
| dev mAP (0.5/1.0/1.5 s cuts) and AUC | | | |
| dev event recall at 0.5 / 1 / 2 false alerts per h (+ median lead s) | | | |
| lead@0.7 / 0.9, warned >= 2.5 s | | | |
| 3-class dev: macro-F1, per-class P/R, balanced accuracy | n/a | | |
| GFLOPs per tick (analytic) / ms per tick (A: 4090, B: phone if exported) | measure | measure | |
| causal check max abs diff | n/a | ~0 | |

Caveat on the "false alerts per hour" row: dev normal driving is the 75 normal val videos x 2 windows x 5 s = ~0.2 h. At 0.5 FA/h that allows 0.1 false alerts, so the three budgets collapse to "zero false alerts on dev" and the thresholds equal each other (the smoke output shows this). It is a coarse number, not comparable to R3's VN figures (0.9 h pooled). A longer dev normal pool would need whole Nexar normal videos (each ~40 s) - a follow-up (`train_rows(negative_windows=...)`), not done.
R3's own Nexar figures: `eval/results/fcw/kdvn_badas_r3b_2026-12-01/` (`eval_all.json` nexar_test_proxy).

## h. Risks and what makes the comparison unfair

1. R3 was fine-tuned end to end on Nexar plus VN and distilled from BADAS-Open; the VLM tower is frozen. A loss for the VLM is partly "frozen vs fine-tuned", not "VLM vs ViT". State it in every table; stage 2 fixes it at extra cost.
2. 224 px squashed input hurts a tower pretrained at 512 px (SigLIP-base-512) or 384 px; 4x4 pooling of the patch grid loses small objects. `--res 448` and `--grid 8` are the first ablations.
3. Image tower, no temporal modelling inside: all motion cue comes from the head over 17 tokens per frame. VLMs with native video towers (Qwen) are excluded by licence and tooling.
4. Label windows differ between the two systems unless `--alert-window 1.5` and the same dev split are used. R3 selected checkpoints on mean(Nexar val, VN val); the VLM head selects on Nexar val only.
5. Variant and epoch selection use dev (150 clips, 75 crashes): noisy; report mAP spread across 3 seeds if budget allows. The official test is scored once.
6. The dev false-alert metric is too small to rank systems (see g).
7. Leakage: none known (Nexar only; train/val/test ids by `split.json`; official test is separate videos). VN holdout is never read.
8. Real-tower code path not run: transformers on the Mac is 4.25 (no SmolVLM class); `run_box.sh probe` is the gate; the attribute path `model.model.vision_model` and the call `tower(pixel_values=...)` are from memory of the Idefics3/SmolVLM code (U). `pip install transformers>=4.50` for SmolVLM support is also U.
9. The "OBSERVE" class has little supervision on Nexar (VLAlert itself had 98 ticks). With `time_of_alert` we get more, but it is a different concept (human-marked danger visible), so the 3-class metrics are ours, not VLAlert's.
10. Parameter and GFLOP numbers for towers are U until the box prints them (extract.py writes `tower_params_m` and `frames_per_s` into `feat_meta.json`).

## Decisions taken with the coordinator (2026-12-02)
Primary/fallback towers as above, no remote-code models; existing clips224 pixels with `--res 448` optional; R3's ALERT window default with the 5 s window by flag; P(ALERT) default plus a separate binary risk head, variant picked on dev before test; per-tick causal evaluation added; 3-class metrics reported next to the R3-comparable mAP.

## Open questions
1. Is there a Nexar clips224 cache or the raw videos on a disk we can reach (local disk is not mounted)? Otherwise the box must download 31 GB and rebuild (+40-60 min, ~$0.5).
2. Do you want a seed repeat (3 x ~5 min of head training, ~$0.1) before the official test?
3. After the dev numbers: is stage 2 (LoRA, ~$1) worth a new budget line?
