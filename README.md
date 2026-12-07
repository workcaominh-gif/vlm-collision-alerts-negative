# VLM collision alerts: two negative results

Two attempts to make a small vision-language model (VLM) useful for dashcam collision warning, and why neither beat the plain small video model. (a) A **VLM alert head** that outputs SILENT / OBSERVE / ALERT per frame (after the VLAlert idea), built on a SmolVLM vision tower, on an LLM body, and on our own ViT-S video trunk with a SmolLM2-360M reasoner ("arm D" family), plus controls without the language model. It did not beat the ViT-S student R3 (Nexar dev mAP 0.924); the best VLM-based variants matched it on Nexar dev and showed a mixed, statistically unresolved difference on the Vietnamese test, and the controls without any language model did as well or better, so the language model contributed nothing measurable. (b) A **reasoning small VLM** in the style of BADAS-Reason that writes a hazard class, place, action, reason and advice for the hot spot. Version 1 reached 0.50 hazard accuracy on 684 validation windows, below the 0.575 majority-class baseline, and collapsed to 20 distinct sentences. Version 2 (Qwen3-VL-4B QLoRA on real frames) was written and unit-tested but never trained. Code, design notes and the result tables are here; the Vietnamese footage is not.

## Demo

<!-- inline-videos -->
**Full demo video (media/demo.mp4, 38 s)** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/8d7aa371-6878-4d19-9684-c4c01795512a


[Full demo video (media/demo.mp4, 38 s)](media/demo.mp4). **It does not show the VLM.** The vision-language heads trained here (arm C, D, reasoner v1) are not on the machine this repo was prepared on and no per-clip output of them was saved, so there is nothing truthful to render. The video shows the small video model they lost to: R3 (ViT-S, from the sibling repo `vietnam-collision-finetune`) scored live on three Nexar test clips (two collisions at about 8 s, one normal drive), with the BADAS-Open curve read from a precomputed series (`results/nexar_demo_series.json`). Banner levels are R3's app levels, 0.5 / 0.9. The end card repeats the dev-table numbers of `results/RESULTS_TABLE.md` (R3 against the VLM arms). Footage: Nexar Collision Prediction dataset excerpts, cited in the video and under Data and licences. Vietnamese clips are third-party and not shown.

![Dev and VN test results](media/dev_and_vn_test.png)

The chart is rendered from `results/RESULTS_TABLE.md` by `scripts/make_chart.py`.

## Results

### (a) VLM alert head

Dev split: 75 crash + 150 normal Nexar clips (0.135 h of normals: the 0.5 / 1 / 2 false-alerts-per-hour budgets are one number). Dev is also what every column was selected on, so it is optimistic for all of them [1].

| | R3 (ViT-S) | SmolVLM tower frozen | tower fine-tuned | LLM body frozen (arm C) |
|---|---|---|---|---|
| mAP | **0.924** | 0.779 (3 seeds 0.772 +- 0.011) | 0.813 | 0.710 |
| AUC | 0.959 | 0.826 | 0.859 | 0.782 |
| event recall at <=1 false alert per hour / median lead | **0.547** / 0.75 s | 0.307 / 2.98 s | 0.213 / 1.75 s | 0.200 / 3.00 s |

Arm D family (R3h trunk frozen and hash-checked, resampler to 64 tokens, SmolLM2-360M with LoRA r16, attention readout with 3 classes and a risk logit, plus rationale text) and controls, Nexar dev [1]:

| | mAP | event recall at 1 FA/h / lead | 3-class macro-F1 |
|---|---|---|---|
| R3 | 0.924 | 0.547 / 0.75 s | n/a |
| D (LM + LoRA, template/teacher text) | 0.927 | 0.347 / 0.75 s | 0.668 |
| D2 (label-conditioned teacher text) | 0.910 | 0.333 / 0.50 s | 0.661 |
| D0 (same, no text loss) | 0.927 | 0.547 / 1.00 s | 0.657 |
| D-noLM "none" (no language model at all) | 0.924 | 0.400 / 0.74 s | 0.636 |
| D-noLM "tiny" (one transformer layer) | 0.914 | 0.347 / 0.50 s | 0.614 |

Vietnamese test, 83 events (usable non-foreign crash/near-miss clips, confidence 0.5 or more) and 225 normal clips (0.49 h); thresholds from validation normals; 95% intervals by bootstrap over source videos [1]. No model reaches recall at 0.5, 1 or 2 false alerts per hour (all about 0), so the headline is the recall-versus-false-alert curve:

| model | normalised area under recall vs FA/h, 0-50 [CI] | recall at 10 / 25 / 50 FA/h | recall at matched 2.0 to 6.1 FA/h [CI] |
|---|---|---|---|
| R3h (small video model) | 0.518 [0.26, 0.70] | 0.19 / 0.64 / 0.72 | 0.11 [0.04, 0.18] (2.0 FA/h) |
| VN-finetuned ViT-S | 0.486 [0.28, 0.68] | 0.39 / 0.55 / 0.70 | 0.30 [0.23, 0.36] (6.1 FA/h) |
| D | 0.582 [0.38, 0.74] | 0.52 / 0.64 / 0.71 | 0.33 [0.23, 0.44] (2.0 FA/h) |
| D0 (no text loss) | 0.584 [0.36, 0.76] | 0.47 / 0.63 / 0.70 | 0.37 [0.28, 0.47] (6.1 FA/h) |
| D-noLM "none" | **0.635** [0.41, 0.79] | 0.51 / 0.69 / 0.76 | 0.25 [0.15, 0.39] (2.0 FA/h) |
| D-noLM "tiny" | 0.458 [0.22, 0.70] | 0.31 / 0.47 / 0.69 | 0.20 [0.13, 0.30] (4.1 FA/h) |

Reading: the intervals overlap for every pair of curve areas. Arm D variants are nominally ahead on the curve and at matched operating points, but the model with no language model (D-noLM "none") has the best area, and D0, which has no text loss, is as good as D. So what helps is the extra trainable head and Vietnamese training data, not the language model. Fixed-threshold FA rates were high for the VLM variants that reached high recall: D0 96 alerts/h [30, 316], D2 131 [43, 411] [1]. On a second, auto-labelled "tail" test set (32 usable events, two-model-agent labels, not human-checked) the tail recall at the matched point was 0.43 [0.17, 0.61] for D against 0.07 for R3h, but n = 14 and the tail slice in the main test has only 4 events: the document itself marks it "no conclusion".

Cost: D fast path 72 ms per window (trunk 49 ms) against R3 alone about 4.5 ms per window in a batch of 8 (222 windows per second); text generation about 490 ms on demand (greedy, no cache). The generated text was mostly memorised template sentences, and the text's decision token agreed with D's own head only 65% of the time (D2 94%) [1].

### (b) Reasoning small VLM

Arm R v1 (frozen kd_vn ViT-S trunk plus its heat map, 64-query resampler, SmolLM2-360M with LoRA, one-line `HAZARD|WHERE|ACTION|REASON|ADVICE` output), Vietnamese validation, 684 windows (heat input on) [2]:

| metric | arm R v1 | majority baseline |
|---|---|---|
| hazard class accuracy, all windows | **0.503** | 0.575 |
| hazard class accuracy, event windows (n = 584) | 0.531 | not recorded |
| action accuracy, event windows | 0.190 | 0.185 |
| advice accuracy | 0.635 | 0.640 |
| distinct generated sentences / ratio | **20** / 0.029 (reference text on the same rows: 0.311) | |
| named class equals culprit class (n = 252) | 0.524 | |
| heat peak inside culprit box (n = 252) | 0.492 | |
| predicted side equals side of heat peak (n = 264) | 0.318 | |

Without the heat input: hazard 0.506, 12 distinct sentences [2]. The text generation latency was 2.4 s for 43 tokens at batch 1 on a rented GPU.

Arm R v2 (Qwen3-VL-4B-Instruct, QLoRA r16, 6 real frames plus the culprit box and a close-up, `src/reason_v2/`): the design, data builder, trainer, evaluator and report scripts exist, and a CPU smoke test with a tiny random model and unit tests passed on the author's machine. **No training or evaluation result was found: not measured.** (Its README says "Nothing here was run on a GPU".) The v1 test split was also not run in the logs found.

[1] `eval/results/fcw/vlm_alert_2026-12-02/RESULTS_TABLE.md` (copy: `results/RESULTS_TABLE.md`); design: `docs/vlm_alert_arm_d_2026-12-02.md` (`docs/arm_d_design.md`).
[2] `eval/fcw/reason2/v1_samples/v1_val_metrics.json` (copy: `results/v1_val_metrics.json`); data stats `results/stats_train_teacher.json`.

## What worked, what failed

Worked:
- The evaluation set-up: one scoring code for every column, thresholds from validation normals only, cluster bootstrap over source videos, a recall-versus-false-alert curve instead of the 0.5/1/2 budgets that collapse on 0.4 h of normals, and no-language-model controls that exposed that the LM was not the active ingredient.
- Hash-checked frozen trunk, so "same eyes" is guaranteed across arms.

Failed:
- A SmolVLM vision tower alone (frozen 0.779 mAP, fine-tuned 0.813) and an LLM body on top of it (0.710) are clearly below the 22.6 M-parameter ViT-S student (0.924).
- Putting an LM on top of the ViT-S trunk did not improve Nexar dev (0.927 against 0.924 mAP), cut event recall at 1 FA/h from 0.547 to 0.347 in the full arm D, costs 72 ms against about 5 ms per window, and was matched or beaten by controls without an LM.
- The rationale text was post-hoc (Vietnamese notes describe the whole clip, the filtered teacher text agrees with the label by construction) and collapsed to a handful of template sentences; it measures consistency, not understanding.
- Reasoning v1: below the majority baseline, 20 distinct sentences, dev cross-entropy overfit (the overfit note is from the author's handover notes, unverified here).
- The long-tail claim (that the LM knows rare actors) could not be tested: the VN test has 4 pooled-tail events (pedestrian 2, bicycle 5, other 3 in the type table).

## How it works

```mermaid
flowchart LR
    F["16 frames, 224 px"] --> T["frozen ViT-S trunk (R3h)<br/>1568 tokens"]
    T --> P["resampler 64 tokens + MLP"]
    P --> L["SmolLM2-360M + LoRA"]
    L --> H["attention readout:<br/>SILENT / OBSERVE / ALERT + risk"]
    L --> X["rationale text (on demand)"]
    T -. control .-> N["D-noLM: head without any LM"]
```

Labels per tick: SILENT / OBSERVE / ALERT from time-to-event and the human alert time (Nexar `time_of_alert`). Training: class-weighted cross-entropy plus a risk BCE, two stages (projector and readout, then LoRA). Reasoner v1: heat-weighted pooling into a "hot" token, teacher-written one-sentence reasons filtered for consistency. See `docs/arm_d_design.md`, `docs/vlm_alert_plan.md`, `docs/reason_v1_readme.md`, `docs/reason_v2_readme.md`, `docs/badas_reasoning_notes.md`.

## How to run

Python 3.11. The demo and the chart need no GPU and no data beyond the bundled clips. Because the VLM weights do not exist here, the demo runs the sibling repo's R3 model: clone both repos side by side.

```bash
git clone <vietnam-collision-finetune repo> && git clone <this repo>
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r vietnam-collision-finetune/requirements.txt     # torch, timm, opencv, numpy, matplotlib (pinned there)
brew install ffmpeg                                            # or any ffmpeg on PATH

# weights: download vn_collision_r3_fp16.pt from the GitHub Release of vietnam-collision-finetune into its release/ folder
mkdir -p vietnam-collision-finetune/release && mv ~/Downloads/vn_collision_r3_fp16.pt vietnam-collision-finetune/release/

cd vlm-collision-alerts-negative
python scripts/make_chart.py          # redraws media/dev_and_vn_test.png from the typed result numbers (prints nothing)
python scripts/render_demo.py --r3-src ../vietnam-collision-finetune/src/fcw \
    --ckpt ../vietnam-collision-finetune/release/vn_collision_r3_fp16.pt \
    --clip media/clips/clip_00132.mp4 media/clips/clip_00546.mp4 media/clips/clip_01969.mp4 \
    --out demo.mp4 --gif demo_preview.gif
# expected output: "media/clips/clip_00132.mp4 {'R3': 0.997, 'BADAS-Open': 0.996}", the same for clip_00546 (0.993 / 0.995)
# and clip_01969 (0.124 / 0.085) (maximum risk per clip), then "wrote demo.mp4" and "wrote demo_preview.gif"; demo.mp4 is about 2 MB
```

`make_chart.py` and `render_demo.py` were run with Python 3.11.15 in an existing venv with the same package versions (not a fresh `pip install`: unverified for a clean install).

The training and evaluation scripts need the Nexar and Vietnamese data (not included), a GPU, and the sibling repo's modules on `PYTHONPATH`. They were **not re-run** after the paths were rewritten; checked now: `src/reason_v1/r_smoke.py` stops with "DATA manifest missing" and `src/reason_v2/smoke_r2.py` with a missing `v1_samples/manifest.jsonl` (both need data), and `src/vlm_alert/smoke.py` and `smoke_d.py` need `pandas`, which was not installed here.

```bash
export PYTHONPATH=$PWD/src/vlm_alert:$PWD/src/reason_v1:$PWD/src/reason_v2:../vietnam-collision-finetune/src/fcw
pip install pandas
python src/vlm_alert/smoke.py                 # CPU end-to-end with a stub tower (needs pandas, opencv)
python src/vlm_alert/smoke_d.py               # arm D smoke with stubs
python src/reason_v1/r_smoke.py               # reasoner v1 smoke (needs the data manifest)
python src/reason_v2/smoke_r2.py              # reasoner v2 smoke (tiny random Qwen3-VL; needs the manifest)
bash src/vlm_alert/run_box.sh all             # GPU box launcher (edit paths first)
```

## Checkpoints

None. See `release/CHECKPOINTS.md`.

## Data and licences

Nexar Collision Prediction dataset (Nexar Open Data License): Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction. Vietnamese clips: aggregate only (2,061 ten-second clips from 142 videos, labelled by model agents; split by source video); footage and ids are not published. Rationale text sources: Vietnamese label notes written by model agents, and text from Qwen2.5-VL-7B-Instruct as teacher. Models: SmolVLM/SmolLM2, Qwen-VL (see `NOTICE.md`).

## Limitations

- Dev and VN test sets are small (75 crash dev clips; 83 VN events, 9 of them crashes); no pairwise difference in the VN curve table is significant.
- Selection and reporting share the dev split for the Nexar columns.
- Vietnamese labels, hazard types and the tail test set are model-made.
- Latency was measured on a rented GPU; nothing was measured on a phone.
- Reasoning v2 is untrained.

## Citation

- VLAlert: "Observe Before You Alert: Adaptive Driver Alerting with Vision-Language Models", arXiv 2609.08130 (as cited in the plan; not re-checked).
- BADAS: arXiv 2510.14876 (Nexar); BADAS-Reason is described in the BADAS-2.0 report (see `docs/badas_reasoning_notes.md`).
- SmolVLM / SmolLM2 (Hugging Face); Qwen2.5-VL and Qwen3-VL (Alibaba); Nexar dataset citation above.
