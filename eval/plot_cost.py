"""
eval/plot_cost.py - accuracy vs median cost, short readable labels.
Run:  python eval/plot_cost.py     ->  outputs/figures/fig3_acc_vs_cost.png
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = pd.read_csv("outputs/results_table.csv")
raw = t[t.columns[0]].astype(str)

def short(s):
    low = s.lower()
    eng = "Paddle" if "paddle" in low else ("Easy" if "easyocr" in low else "")
    if s.startswith("ocr_llm"):
        model = "4B text" if "4B text" in s else "VL text"
        return f"ocr_llm ({eng}, {model})"
    if s.startswith("ocr_vlm"):
        return f"ocr_vlm ({eng})"
    return "vlm"

t["label"] = raw.map(short)
t["mode"] = t["label"].str.split(" ").str[0]
t["acc"] = t["acc_all"].map(lambda a: a * 100 if a <= 1 else a)
col = {"ocr_llm": "#e76f51", "ocr_vlm": "#457b9d", "vlm": "#2a9d8f"}

# label offsets (points) cycled so neighbouring points do not overlap
offsets = [(8, 6), (8, -14), (-10, 12), (8, 18), (-10, -16), (8, -4), (8, 8)]

fig, ax = plt.subplots(figsize=(10, 6))
for i, r in t.reset_index(drop=True).iterrows():
    ax.scatter(r["cost_median"], r["acc"], s=110, color=col[r["mode"]], zorder=3)
    dx, dy = offsets[i % len(offsets)]
    ax.annotate(r["label"], (r["cost_median"], r["acc"]), fontsize=9,
                xytext=(dx, dy), textcoords="offset points",
                ha="left" if dx > 0 else "right")
ax.set_xlim(t["cost_median"].min() - 0.4, t["cost_median"].max() + 1.2)
ax.set_ylim(t["acc"].min() - 5, t["acc"].max() + 5)
ax.set_xlabel("Median cost per question (s) = OCR time + generation latency")
ax.set_ylabel("Accuracy (%)  [after manual verification]")
ax.set_title("Accuracy vs cost (n=100)  -  up and left is better")
ax.grid(alpha=0.3, zorder=0)
plt.tight_layout()
out = Path("outputs/figures"); out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / "fig3_acc_vs_cost.png", dpi=200)
print("saved", out / "fig3_acc_vs_cost.png")