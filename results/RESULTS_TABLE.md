# VLM-alert dev table (val split: 75 crash + 150 normal clips; same scoring code for every column; official test NOT run)
| | R3 (ViT-S, same dev) | VLM vision tower frozen (stage 1, c01) | VLM tower fine-tuned (stage 2, all 12 blocks) | LLM-body frozen (arm C) |
|---|---|---|---|---|
| mAP (0.5/1.0/1.5 s cuts) | 0.924 | 0.779 (3 seeds 0.772 +- 0.011) | 0.813 | 0.710 |
| AP@0.5 / 1.0 / 1.5 | 0.977 / 0.942 / 0.852 | 0.804 / 0.788 / 0.745 | 0.872 / 0.807 / 0.758 | 0.715 / 0.710 / 0.706 |
| AUC | 0.959 | 0.826 | 0.859 | 0.782 |
| event recall at <=1 FA/h (n=75; 0.5/1/2 identical, dev normal = 0.135 h) / median lead s | 0.547 / 0.75 | 0.307 / 2.98 | 0.213 / 1.75 | 0.200 / 3.00 |
| 3-class macro-F1 (argmax) / dev-tuned bias | n/a | 0.484 / 0.507 | 0.468 / 0.521 | 0.330 / 0.442 |
| params (measured) | 22.6 M | tower 86.4 M + head 2.05 M | same (86.4 M tower, all trainable) | 507.5 M (vision 86.4 + LM 361.9) + head 2.09 M |
| GFLOPs per frame / per 16-frame tick (analytic) | ~60 per tick (plan, U), R3 re-runs 16 frames | 33.9 per frame at 224 px; streaming tick = 1 new frame + head | same | 177 (tower, 512 px) per new frame + 940 (LM, 1299 tokens) per tick |
| speed on the 4090 | 222 windows/s (batch 8) | 2474 frames/s extraction | same architecture | 91.5 windows/s batched, 16.1 ms per tick at batch 1 (3.4 tower + 12.7 LM) |
Selection: epoch + score variant on dev for every column (R3's epoch was also chosen on Nexar val + VN val), so dev is optimistic for all; dev is 75 crash clips (noisy).
Prompt (arm C, recorded in llm_feat/feat_meta.json): "You are a dashcam driving assistant. Look at the road and answer yes or no: will a collision happen in the next few seconds?"
Arm C input: model's own video chat template, 16 frames at 8 fps, 1299 tokens/window (1024 image tokens), frames 224->512 bicubic. Readout: last position + mean over image tokens, layer 32 and layer 16.

---

# Arm D family and the no-LM controls (2026-12-02, box 63645741) - FINAL

R3h trunk (frozen, byte-identical, hash-checked) -> resampler(64) + MLP -> [SmolLM2-360M + LoRA r16] -> attention readout (3 classes + risk) + rationale text. All arms: same trunk, same data (Nexar train + VN train, source videos disjoint from VN val/test), same two-stage schedule, selection = mean(Nexar val mAP, VN-val normalised recall-vs-FA/h area 0-50 FA/h) (stage-1 epoch of D was picked with the older recall@1FA/h rule). VN test read once; thresholds only from VN val.

| arm | what | trainable params | text |
|---|---|---|---|
| D | LM + LoRA, teacher-filtered Nexar text + VN notes | 5.6 M head + 8.7 M LoRA | template/teacher (38% teacher-kept) |
| D2 | as D, ALERT/OBSERVE Nexar text from a LABEL-CONDITIONED teacher (post-hoc, train only; only 168 distinct texts in 3585 windows) | same | label-conditioned |
| D0 | as D, lam = 0 (no text loss; LM + LoRA kept) | same | none |
| D-noLM none | NO language model: projected tokens + prompt embeddings straight into the readout | 5.6 M | none |
| D-noLM tiny | one transformer layer (d 960, 8 heads, ff 1920) instead of the LM | 13.0 M | none |

## VN TEST (83 events = usable, non-foreign crash/near-miss clips with confidence >= 0.5; 225 normals, 0.49 h). Recall-vs-FA/h curve; 95% cluster-bootstrap CIs over source videos
0.5 / 1 / 2 FA/h: no model reaches them on this data (all ~0 recall), so the headline is the curve (recall at 10 / 25 / 50 FA/h, normalised area 0-50) and MATCHED operating points: thresholds chosen on VN VAL so that val FA/h equals R3h's at its 0.9 / 0.971, applied to test.

| model (VN train data in its training?) | AUC 0-50 [CI] | rec@10 | rec@25 | rec@50 | matched to R3h@0.9: test FA/h, recall [CI] | matched@0.971: recall [CI] |
|---|---|---|---|---|---|---|
| R3h = R3 FCW scores (yes: kd_vn recipe, VN train labels, from A+ init; the h checkpoint only adds a heat head) | 0.518 [0.26, 0.70] | 0.19 | 0.64 | 0.72 | 2.0, 0.11 [0.04, 0.18] | 0.08 [0.03, 0.15] |
| R3b (yes, same recipe + hard negatives) | 0.424 [0.19, 0.66] | 0.25 | 0.43 | 0.67 | 6.1, 0.13 [0.04, 0.23] | 0.08 [0.01, 0.15] |
| VN-finetuned vn_jepa_prod (yes: vn_finetune.py, VN train 24/222/677 per loop docs) | 0.486 [0.28, 0.68] | 0.39 | 0.55 | 0.70 | 6.1, 0.30 [0.23, 0.36] | 0.23 [0.16, 0.28] |
| A+ (self-supervised world-model recipe; watched ~70 h unlabelled Vietnamese video per the data-waterfall file; VN labelled train: UNVERIFIED, not found) | 0.188 [0.12, 0.39] | 0.14 | 0.22 | 0.27 | 8.2, 0.14 [0.08, 0.20] | 0.11 [0.04, 0.17] |
| A (self-supervised stage-1; VN labelled: UNVERIFIED) | 0.166 [0.10, 0.35] | 0.10 | 0.18 | 0.25 | 10.2, 0.12 [0.05, 0.18] | 0.10 [0.04, 0.15] |
| original student_vits_jepa_prod (Nexar-only: official test 0.907/0.900, before the VN fine-tune) | 0.183 [0.11, 0.39] | 0.11 | 0.19 | 0.25 | 10.2, 0.16 [0.09, 0.21] | 0.12 [0.06, 0.18] |
| **D** | 0.582 [0.38, 0.74] | 0.52 | 0.64 | 0.71 | 2.0, 0.33 [0.23, 0.44] | 0.20 [0.15, 0.29] |
| D2 | 0.541 [0.26, 0.76] | 0.43 | 0.57 | 0.69 | 6.1, 0.29 [0.19, 0.39] | 0.11 [0.04, 0.18] |
| **D0 (lam 0)** | 0.584 [0.36, 0.76] | 0.47 | 0.63 | 0.70 | 6.1, 0.37 [0.28, 0.47] | 0.25 [0.17, 0.34] |
| **D-noLM none** | 0.635 [0.41, 0.79] | 0.51 | 0.69 | 0.76 | 2.0, 0.25 [0.15, 0.39] | 0.20 [0.12, 0.31] |
| D-noLM tiny | 0.458 [0.22, 0.70] | 0.31 | 0.47 | 0.69 | 4.1, 0.20 [0.13, 0.30] | 0.08 [0.04, 0.14] |

Fixed thresholds (alerts per hour on VN-test normals [CI], recall, median lead): R3h at 0.9: 2.0 [0, 9.1], 0.11, 0.73 s; VN-finetuned 85.9 [35, 249], 0.80, 1.63 s; D 12.3 [0, 47], 0.59, 1.5 s; D0 96 [30, 316], 0.82, 1.73 s; D2 131 [43, 411], 0.84, 2.13 s. (D-noLM scores are on another scale: use the matched columns.) FA/h at the clip start: excluding the first 1.0 s lowers FA/h 17-21% and one-alert-per-clip 33-40% for the high-FA students; rankings unchanged (not applied).
Slices (VN test): ALL 83, HEAD 79, POOLED_TAIL only 4 events (NO CONCLUSION). Head AUC: R3h 0.517, D 0.603, D2 0.563, D0 0.613, D-noLM none 0.653, tiny 0.478.

## Auto-labelled tail test set vn_tail_test_v1 (labels from two model agents, NOT human-labelled; 32 usable events, 101 short normal segments)
Matched-0.9 operating point (thresholds from VN val); FA axis of curve metrics from the main VN-test normals. "literal" = tail manifest action strings (cut-in is unseen in the main data's cut_in => 7 cut-in events become "tail"); "normalised" = '-'->'_' (defensible). Recall [CI]:

| model | literal POOLED_TAIL n=14 | literal combined tail n=18 | normalised POOLED_TAIL n=7 | normalised combined n=11 | tail-set normals alerts / 10 s clip |
|---|---|---|---|---|---|
| R3h | 0.07 [0.00, 0.17] | 0.06 [0.00, 0.14] | 0.00 | 0.00 | 0.12 |
| VN-finetuned | 0.14 [0.00, 0.29] | 0.11 [0.00, 0.23] | 0.14 | 0.09 | 0.05 |
| D | 0.43 [0.17, 0.61] | 0.33 [0.07, 0.55] | 0.43 [0.11, 0.83] | 0.27 [0.07, 0.67] | 0.10 |
| D2 | 0.36 [0.08, 0.58] | 0.28 [0.06, 0.50] | 0.29 [0.00, 0.67] | 0.18 | 0.14 |
| D0 | 0.36 [0.08, 0.58] | 0.28 [0.06, 0.50] | 0.29 | 0.18 | 0.07 |
| D-noLM none | 0.21 [0.00, 0.39] | 0.17 [0.00, 0.35] | 0.14 | 0.09 | 0.20 |
| D-noLM tiny | 0.29 [0.08, 0.44] | 0.22 [0.06, 0.39] | 0.29 | 0.18 | 0.17 |

Curve (AUC 0-50, recall on tail events vs FA/h of main normals), literal POOLED_TAIL: R3h 0.463, D 0.482, D2 0.437, D0 0.452, none 0.474, tiny 0.484. n = 11-18: no conclusion; per-event hit table in armd/final/report_tail_*_final.md.

## Nexar dev (same dev split and scorer as the SmolVLM columns above)
| | mAP | AP@0.5/1.0/1.5 | AUC | event recall @1FA/h (n=75) / lead | 3-class macro-F1 / balanced acc |
|---|---|---|---|---|---|
| R3 | 0.924 | 0.977 / 0.942 / 0.852 | 0.959 | 0.547 / 0.75 s | n/a |
| D | 0.927 | 0.969 / 0.937 / 0.874 | 0.963 | 0.347 / 0.75 s | 0.668 / 0.692 |
| D2 | 0.910 | 0.971 / 0.921 / 0.839 | 0.956 | 0.333 / 0.50 s | 0.661 / 0.658 |
| D0 | 0.927 | 0.976 / 0.938 / 0.868 | 0.962 | 0.547 / 1.00 s | 0.657 / 0.656 |
| D-noLM none | 0.924 | 0.980 / 0.930 / 0.861 | 0.953 | 0.400 / 0.74 s | 0.636 / 0.618 |
| D-noLM tiny | 0.914 | 0.969 / 0.932 / 0.840 | 0.956 | 0.347 / 0.50 s | 0.614 / 0.633 |

## Cost and latency (RTX 4090, batch 8, measured by `eval_real armd` unless noted)
- R3 alone: 22.6 M params, 222 windows/s (4.5 ms per window in batch 8, measured earlier).
- D / D0: R3 trunk 21.9 M + projector/readout 5.6 M + SmolLM2 361.9 M + LoRA 8.7 M. Fast path (trunk + LM prefix pass + readout, no text) 72 ms (D) / 74 ms (D0); of that the trunk is 49 ms. Text generation (greedy, no KV cache) about 490 ms on demand (D; D0 was never trained to write text). D2's latency fields were measured while other jobs shared the GPU (135 ms) and are not comparable.
- D-noLM: trunk + 5.6 M head; no LM forward (latency not separately measured; the head is a cross-attention over 64+25 tokens).
- Text: D text parses 100%; decision token agrees with D's own head 65% (D) / 94% (D2); the generated text is mostly the memorised template sentences.

## Verdict (plain language)
The gain comes from refitting a resampler + attention readout on VN train data on top of R3's frozen tokens, not from the language model or the rationale text. Every refitted head beats R3h at matched false-alert rates on VN test (recall 0.20-0.37 against 0.11 at R3h's 0.9 point; CIs vs R3h do not overlap for D, D0, VN-finetuned), and Nexar accuracy is unchanged (mAP 0.91-0.93, R3 0.924). Taking the language model and its text out (D-noLM none, 5.6 M trainable) does as well on the VN-test curve (AUC 0.635 vs D 0.582, overlapping CIs); training with no text loss at all (D0) is as good as D (0.584, matched recall 0.37 vs 0.33); richer label-conditioned text (D2) did not help. The tail set suggests the LM-based arms may catch more tail events at the matched point (D 0.43 vs D-noLM none 0.21 on 14 events), but every CI overlaps, the set is auto-labelled and n is 7-18, so no tail benefit of the LM is demonstrated; across the whole curve the tail results are tied. Cost: the LM adds about 360 M parameters and 20+ ms (and ~0.5 s for text) per tick for no demonstrated alert gain. If a head goes on top of R3 on the phone, the evidence supports the 5.6 M D-noLM head (export_dnolm_head/), re-deriving its thresholds on VN val (the matched-0.9 threshold is about 0.80).
Caveats: VN test n=83 with 4 pooled-tail events; FA/h CIs are wide (0.49 h of normals); val-to-test FA/h transfers poorly (R3h 24 FA/h on val vs 2 on test at 0.9); epoch/variant selection used Nexar val + VN val only (R3's was chosen the same way).
