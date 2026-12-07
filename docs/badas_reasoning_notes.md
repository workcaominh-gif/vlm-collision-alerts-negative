# BADAS reasoning: what the papers say (read 2026-12-04)

Sources (fetched today with WebFetch, which summarises with a small model; quotes below are the fetched text, not a PDF read by me - mark U where only paraphrased):
- BADAS-2.0, "Beyond the Beep: Scalable Collision Anticipation and Real-Time Explainability with BADAS-2.0": https://arxiv.org/abs/2604.05767 (HTML https://arxiv.org/html/2604.05767). The reasoning part is Section 6.2 "BADAS-Reason" (4 stages) + Table 5.
- BADAS-3.0: https://arxiv.org/html/2611.26294 - NO reasoning section, no VLM, no text output (1B video ViT + trajectory/risk/speed/ego-pose heads; 43 ms, 1.9 GiB on an A100). Only the first 100,000 of 132,611 characters were read (U for the appendix tail). It cites Alpamayo-R1 (Cosmos-Reason VLM, chain-of-causation) and Qwen-Drive (4B VLM) only as slow baselines (967 ms to 5 s per 2 s window on an A100).
- Hugging Face: https://huggingface.co/nexar-ai returned 404 to WebFetch; a web search shows the org hosts BADAS-Open (video classification) only. No BADAS-Reason model or card found; the paper says "The model is available to enterprise customers via the Nexar platform" (closed). Other BADAS paper (1.0): https://arxiv.org/abs/2510.14876 (not read for reasoning).

## BADAS-Reason, Section 6.2
| item | what the paper says |
|---|---|
| VLM | Qwen3-VL-4B-Instruct. "We fine-tune Qwen3-VL-4B-Instruct with QLoRA (rank 16, 11.8M of 4,400M parameters trainable)". Table 7 also lists a Qwen3-VL-2B baseline the text does not describe (U). |
| Input | Abstract: "a fine-tuned vision-language model that ingests the last video frame together with its heatmap". Stage 3: "Images are prepared as bounding-box-cropped frames (256x256, JPEG)", i.e. ONE peak-risk frame per video with the BADAS attention boxes drawn. Ablation: "adding heatmap overlays hurts performance (validation loss 0.628 vs. 0.612)". So the abstract and the ablation disagree: the shipped model uses box crops, not heat overlays. The risk score is not stated as an input. Token count not reported. |
| Text targets | Stage 1: "We run BADAS-2.0 with attention attribution enabled on 8,680 dashcam videos" with human-authored scene descriptions. Stage 2: "Gemini converts each human description into the structured {reasoning, action} JSON schema" (given the peak frame + human text), "yielding 6,862 valid samples at 99.6% parse rate". So: human text -> teacher LLM -> JSON. |
| Output | JSON: "a one-sentence hazard description and a 2-4 word driver command". |
| Recipe | QLoRA rank 16, loss on assistant tokens only, cosine LR 1e-4, batch 16, 3 epochs + early stopping, one NVIDIA L4 (24 GB), 80/10/10 hash split (numbers as fetched). Steps, alpha, dropout not reported. |
| Eval (Table 5, n=887) | baseline Qwen3-VL-4B: loss 2.657, perplexity 14.25, action match 12.2%. Fine-tuned: loss 0.612, perplexity 1.84, action match 43.6% (exact string match against human command; the paper itself says this underestimates semantic accuracy). Fig. 5: three qualitative examples. No human rating of explanation quality. |
| Latency | Not reported for the VLM; Section 2 says "natural-language reasoning at real-time speed" with no number. The 125 ms budget is for the BADAS detector. |

## What this means for us (decisions)
1. Their recipe = one frame + boxes + LoRA on a 4B VLM, text from humans->LLM, eval = perplexity + exact action match. Ours (arm R) follows the spirit (LoRA on a small LM, structured short output, assistant-token loss, hash/held-out split) but our eyes are the kd_vn video trunk, not a frame crop.
2. Their own ablation says a heat OVERLAY on the image hurts. So the default arm R does NOT overlay heat on pixels; heat enters as a channel and a heat-weighted "hot" token on the trunk tokens (our heat is the model's own analytic map). The overlay keyframe variant is kept as an optional A/B only (not coded in v1; see design doc in README). This is a deviation from the task text ("optionally a small RGB keyframe with heat overlaid ... if BADAS does that"): BADAS's abstract says yes, its ablation says it hurts, so it is off by default.
3. Their eval is weak (exact match 43.6%); we add per-field accuracy, grounding to the culprit, distinct ratio and a side-by-side sheet.
4. No released weights to compare against; the only "incumbent" for text is nothing. Compare instead: heat on vs heat off, and the label-only template baseline.
