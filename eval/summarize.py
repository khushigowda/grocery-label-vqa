"""
Results table from the rescored baseline files.

Reads every  outputs/rescored/*.json  (written by eval/rescore.py), one row per file.
Files from the first VLM run (rows without an `ocr_engine` field) are skipped, because
their latency was measured while the machine was busy.

Columns:
  n            number of questions
  acc_*        accuracy in % with the `correct` verdict (manual overrides included)
  lat_median   median model latency per question, seconds
  cost_median  median (ocr_time + latency) per question: what one query costs on that path
  tokens_mean  mean input tokens per question
  ocr_mean     mean OCR time per question, seconds ("-" for the VLM-only run)
  overrides    number of rows whose score was set by a manual decision

  python eval/summarize.py
Also writes outputs/results_table.csv
"""
import csv, glob, json, os, re, statistics as st

paths = sorted(glob.glob("outputs/rescored/*.json"))
if not paths:
    raise SystemExit("No files in outputs/rescored/. Run eval/rescore.py first.")

BASELINE = {"vlm": "image only", "ocr_llm": "OCR text only", "ocr_vlm": "image + OCR text"}
ORDER = {"vlm": 0, "ocr_llm": 1, "ocr_vlm": 2}
table = []

for path in paths:
    rows = json.load(open(path, encoding="utf-8"))
    base = os.path.basename(path)

    if "ocr_engine" not in rows[0]:
        print(f"skipped (old run, no ocr_engine field): {base}")
        continue

    mode = next((m for m in ("ocr_llm", "ocr_vlm", "vlm") if base.startswith(m + "_")), "?")
    size = re.search(r"_s(\d+)(?:_\w+)?\.json$", base) if mode in ("vlm", "ocr_vlm") else None
    model = rows[0]["model"].split("/")[-1]
    engine = rows[0].get("ocr_engine", "")
    prompt = rows[0].get("prompt", "base")                  # older files have no prompt field

    def acc(sub):
        return 100 * sum(r["correct"] for r in sub) / len(sub) if sub else float("nan")

    des = [r for r in rows if r["qtype"] == "descriptive"]
    rea = [r for r in rows if r["qtype"] == "reasoning"]
    cost = [(r["ocr_time"] or 0) + r["latency"] for r in rows]
    ocr_times = [r["ocr_time"] for r in rows if r.get("ocr_time")]

    label = f"{mode} ({BASELINE.get(mode, '?')})"
    if mode == "ocr_llm" and "VL" in model:
        label += " [text-only same VL weights]"          # no comma, so the CSV needs no quoting
    label += f" | {model}"
    if engine and engine != "noocr":
        label += f" | {engine}"
    label += f" | prompt {prompt}"
    if size:
        label += f" | {size.group(1)}px"

    table.append(dict(
        run=label, sort=(ORDER.get(mode, 9), engine, "VL" in model, prompt),
        n=len(rows),
        acc_all=round(acc(rows), 1),
        acc_desc=round(acc(des), 1),
        acc_reas=round(acc(rea), 1),
        lat_median=round(st.median(r["latency"] for r in rows), 2),
        cost_median=round(st.median(cost), 2),
        tokens_mean=round(st.mean(r["n_tokens"] for r in rows)),
        ocr_mean=round(st.mean(ocr_times), 2) if ocr_times else "-",
        overrides=sum(bool(r.get("manual_override")) for r in rows)))

if not table:
    raise SystemExit("Nothing to show: all files were skipped.")
table.sort(key=lambda d: d["sort"])

cols = ["n", "acc_all", "acc_desc", "acc_reas", "lat_median", "cost_median", "tokens_mean", "ocr_mean", "overrides"]
w0 = max(len(r["run"]) for r in table) + 2                  # first column fits the longest label
print(f"\n{'run':<{w0}}" + "".join(f"{c:>13}" for c in cols))
print("-" * (w0 + 13 * len(cols)))
for r in table:
    print(f"{r['run']:<{w0}}" + "".join(f"{str(r[c]):>13}" for c in cols))

with open("outputs/results_table.csv", "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Excel opens it cleanly
    wr = csv.DictWriter(f, fieldnames=["run"] + cols, extrasaction="ignore")
    wr.writeheader()
    wr.writerows(table)
print("\nsaved outputs/results_table.csv (open it in Excel for a clean table)")