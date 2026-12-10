"""
eval/make_figures.py
  fig1_oracle_overlap.png : per path, both right / only vlm right / only path right / neither
  fig2_acc_by_type.png    : accuracy by question type (descriptive / reasoning)
  fig3_acc_vs_cost.png    : accuracy vs median cost (from outputs/results_table.csv, if present)

Run:  python eval/make_figures.py
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # no display needed
import matplotlib.pyplot as plt

df = pd.read_csv("outputs/oracle_questions.csv")
out = Path("outputs/figures"); out.mkdir(parents=True, exist_ok=True)

PATHS = {   # csv suffix -> label
    "paddle_4b":  "ocr_llm\n(Paddle, 4B text)",
    "paddle_vl":  "ocr_llm\n(Paddle, VL text)",
    "paddle_img": "ocr_vlm\n(Paddle)",
    "easy_4b":    "ocr_llm\n(Easy, 4B text)",
    "easy_vl":    "ocr_llm\n(Easy, VL text)",
    "easy_img":   "ocr_vlm\n(Easy)",
}
COLORS = {"Both right": "#2a9d8f", "Only vlm right": "#e9c46a",
          "Only path right": "#457b9d", "Neither": "#c9c9c9"}

# ---------------- Figure 1: overlap with the vlm baseline (stacked bars)
rows = []
for k in PATHS:
    x, v = df[f"ok_{k}"], df["ok_vlm"]
    rows.append({"Both right": ((v == 1) & (x == 1)).sum(),
                 "Only vlm right": ((v == 1) & (x == 0)).sum(),
                 "Only path right": ((v == 0) & (x == 1)).sum(),
                 "Neither": ((v == 0) & (x == 0)).sum()})
ov = pd.DataFrame(rows, index=list(PATHS.values()))
ax = ov.plot(kind="bar", stacked=True, figsize=(9, 5), color=[COLORS[c] for c in ov.columns])
ax.set_ylabel("Questions (n=100)")
ax.set_title("Where each path agrees with the vlm baseline")
plt.xticks(rotation=0, fontsize=8)
plt.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
plt.tight_layout(); plt.savefig(out / "fig1_oracle_overlap.png", dpi=200); plt.close()

# ---------------- Figure 2: accuracy by question type
accs = {"vlm": df.groupby("qtype")["ok_vlm"].mean()}
for k, lab in PATHS.items():
    accs[lab.replace("\n", " ")] = df.groupby("qtype")[f"ok_{k}"].mean()
acc = pd.DataFrame(accs).T * 100
ax = acc.plot(kind="bar", figsize=(9, 5.5), color=["#2a9d8f", "#e76f51"])
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 110)                                   # headroom so the legend never covers a bar
ax.set_title("Accuracy by question type (50 questions each)")
plt.xticks(rotation=25, ha="right", fontsize=8)
plt.legend(title="", loc="upper center", ncol=2)      # legend in the free space above the bars
plt.tight_layout(); plt.savefig(out / "fig2_acc_by_type.png", dpi=200); plt.close()

# ---------------- Figure 3: accuracy vs cost (needs results_table.csv)
table = Path("outputs/results_table.csv")
if table.exists():
    t = pd.read_csv(table)
    t["label"] = (t[t.columns[0]].astype(str)
                  .str.replace("Qwen3-4B-Instruct-2507", "4B text")
                  .str.replace("Qwen3-VL-4B-Instruct", "VL")
                  .str.replace("_nutritionqa", "").str.replace("_s1280", ""))
    col = {"ocr_llm": "#e76f51", "ocr_vlm": "#457b9d", "vlm": "#2a9d8f"}
    def color_of(s):
        for k in ("ocr_llm", "ocr_vlm", "vlm"):       # test ocr_* before vlm
            if s.startswith(k): return col[k]
        return "#888888"
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, r in t.iterrows():
        y = r["acc_all"] * (100 if r["acc_all"] <= 1 else 1)
        ax.scatter(r["cost_median"], y, s=90, color=color_of(r["label"]), zorder=3)
        ax.annotate(r["label"], (r["cost_median"], y), fontsize=7,
                    xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("Median cost per question (s) = OCR time + latency")
    ax.set_ylabel("Accuracy (%)  [after manual verification]")
    ax.set_title("Accuracy vs cost (n=100)")
    ax.grid(alpha=0.3, zorder=0)
    plt.tight_layout(); plt.savefig(out / "fig3_acc_vs_cost.png", dpi=200); plt.close()
else:
    print("results_table.csv not found - skipped fig3")

print(ov.to_string()); print(acc.round(1).to_string()); print("saved to", out)