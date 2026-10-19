import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

models = ["SmolLM3", "Falcon3", "Granite-micro", "Phi-4-mini", "Qwen3-4B"]
paper = [-17.3, -9.8, 4.2, -7.3, -13.2]
m4 = [224.6, 209.9, 313.2, 201.3, 195.4]
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
y = range(len(models))
h = 0.36
ax.barh([i - h / 2 for i in y], paper, h, color="#2a78d6", label="Paper (RTX PRO 5000, CUDA)")
ax.barh([i + h / 2 for i in y], m4, h, color="#eb6834", label="This work (M4, MPS)")
for i, (p, m) in enumerate(zip(paper, m4)):
    ax.text(p + (4 if p >= 0 else -4), i - h / 2, f"{p:+.0f}%", va="center", ha="left" if p >= 0 else "right", fontsize=8, color="#333")
    ax.text(m + 4, i + h / 2, f"{m:+.0f}%", va="center", ha="left", fontsize=8, color="#333")
ax.set_yticks(list(y), models, fontsize=9)
ax.invert_yaxis()
ax.axvline(0, color="#888", lw=0.8)
ax.set_xlim(-40, 360)
ax.set_xlabel("Decode GPU energy per token, NF4 vs bf16 (%)", fontsize=9)
ax.tick_params(axis="x", labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
ax.legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("work/report/nf4_energy.png")
