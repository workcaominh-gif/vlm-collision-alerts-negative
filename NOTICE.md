# Third-party

| Item | Use | Licence |
|---|---|---|
| SmolVLM / SmolVLM2 and SmolLM2 (Hugging Face) | Vision tower and 360M language model for the alert head and reasoner. Not included | Apache-2.0 (as listed on the model cards, unverified here) |
| Qwen2.5-VL-7B-Instruct, Qwen3-VL-4B-Instruct (Alibaba) | Teacher for rationale text (v1) and base VLM for the reasoning v2 code. Not included; v2 was never trained | Apache-2.0 (as noted in the design docs, unverified) |
| VideoMAE V2 ViT-S trunk (via the R3 student) | Frozen "eyes" of arm D. Code in the sibling repo `vietnam-collision-finetune` | MIT |
| BADAS-Open (Nexar) | Teacher of the R3 student | Apache-2.0 |
| Nexar Collision Prediction dataset | Training and dev clips, not included | Nexar Open Data License. Citation: Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction |
| Vietnamese dashcam clips from public online videos | VN train/test, not included, not redistributable | rights stay with uploaders |
| "Observe Before You Alert" (VLAlert, arXiv 2609.08130) and BADAS-Reason (BADAS-2.0 paper) | Methods re-implemented at small scale; no code copied | see the papers |
