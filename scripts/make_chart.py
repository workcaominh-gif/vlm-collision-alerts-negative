"""Chart of the dev table in results/RESULTS_TABLE.md (numbers typed from that file)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
n = ["R3 (ViT-S)", "SmolVLM tower\nfrozen", "tower\nfine-tuned", "LLM body\nfrozen (arm C)"]
m = [0.924, 0.779, 0.813, 0.710]
ax[0].bar(n, m, color=["#1b6ca8", "#b2182b", "#b2182b", "#b2182b"])
for i, v in enumerate(m):
    ax[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
ax[0].set_ylim(0, 1); ax[0].set_ylabel("Nexar dev mAP"); ax[0].set_title("Vision-tower / LLM-body arms (dev: 75 crash + 150 normal)", fontsize=8)
ax[0].tick_params(axis="x", labelsize=7)
n2 = ["R3h", "VN-finetuned\nViT-S", "D (LM+LoRA)", "D0 (no text\nloss)", "D-noLM\n(no LM)"]
a = [0.518, 0.486, 0.582, 0.584, 0.635]
lo = [0.26, 0.28, 0.38, 0.36, 0.41]
hi = [0.70, 0.68, 0.74, 0.76, 0.79]
ax[1].bar(n2, a, yerr=[[x - l for x, l in zip(a, lo)], [h - x for x, h in zip(a, hi)]], color=["#1b6ca8", "#1b6ca8", "#b2182b", "#b2182b", "#999999"], capsize=3)
ax[1].set_ylim(0, 1); ax[1].set_ylabel("normalised recall-vs-FA/h area, 0-50 FA/h"); ax[1].set_title("VN test (83 events), 95% CI over source videos", fontsize=8)
ax[1].tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig("media/dev_and_vn_test.png", dpi=150)
