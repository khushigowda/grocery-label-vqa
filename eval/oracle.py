"""
Oracle analysis: how much could routing between two paths gain?

  python eval/oracle.py            # uses `correct` (with manual overrides)
  python eval/oracle.py --auto     # uses `correct_auto` (automatic metric only)

Reads outputs/rescored/*.json (run eval/rescore.py first).

For each OCR path X it compares VLM-only against X, question by question:
  both right | only VLM right | only X right | neither
oracle accuracy = at least one of the two is right; gap = oracle minus the better single path.
Cost-aware oracle: use X when X is right (cost ocr_time + latency_X), otherwise the VLM
(cost ocr_time + latency_VLM, because routing needs the OCR step first).

Also writes outputs/oracle_questions.csv: one row per question with the verdict and the answer
of every path, for picking example questions.
"""
import csv, glob, json, statistics as st, sys

KEY = "correct_auto" if "--auto" in sys.argv else "correct"
D = "outputs/rescored/"

# (short name, readable name, file pattern)
PATHS = [
    ("vlm",        "VLM only",                      D + "vlm_noocr_*.json"),
    ("paddle_4b",  "OCR text, Paddle, Qwen3-4B",    D + "ocr_llm_paddle_Qwen3-4B-Instruct-2507_*.json"),
    ("paddle_vl",  "OCR text, Paddle, VL weights",  D + "ocr_llm_paddle_Qwen3-VL-4B-Instruct_*.json"),
    ("paddle_img", "OCR text + image, Paddle",      D + "ocr_vlm_paddle_*.json"),
    ("easy_4b",    "OCR text, EasyOCR, Qwen3-4B",   D + "ocr_llm_easyocr_Qwen3-4B-Instruct-2507_*.json"),
    ("easy_vl",    "OCR text, EasyOCR, VL weights", D + "ocr_llm_easyocr_Qwen3-VL-4B-Instruct_*.json"),
    ("easy_img",   "OCR text + image, EasyOCR",     D + "ocr_vlm_easyocr_*.json"),
]


def load(pattern):
    files = glob.glob(pattern)
    if not files:
        return None
    return {r["id"]: r for r in json.load(open(files[0], encoding="utf-8"))}


data = {short: load(pat) for short, _, pat in PATHS}
if data["vlm"] is None:
    sys.exit("VLM-only result not found in outputs/rescored/. Run eval/rescore.py first.")
v = data["vlm"]
print(f"metric: {KEY}   questions: {len(v)}\n")

# ---------------------------------------------------------------------------
# VLM against each OCR path
# ---------------------------------------------------------------------------
for short, name, _ in PATHS[1:]:
    x = data[short]
    if x is None:
        print(f"[skipped: {name} not found]\n")
        continue
    ids = [i for i in v if i in x]
    both = [i for i in ids if v[i][KEY] and x[i][KEY]]
    only_v = [i for i in ids if v[i][KEY] and not x[i][KEY]]
    only_x = [i for i in ids if x[i][KEY] and not v[i][KEY]]
    neither = [i for i in ids if not v[i][KEY] and not x[i][KEY]]
    n = len(ids)
    acc_v, acc_x = (len(both) + len(only_v)) / n, (len(both) + len(only_x)) / n
    oracle = (len(both) + len(only_v) + len(only_x)) / n

    cost_vlm, cost_oracle = [], []
    for i in ids:
        ocr_t = x[i].get("ocr_time") or 0
        cost_vlm.append(v[i]["latency"])
        cost_oracle.append(ocr_t + (x[i]["latency"] if x[i][KEY] else v[i]["latency"]))

    print(f"=== {name}  vs  VLM only ===")
    print(f"  both right {len(both):3d} | only VLM right {len(only_v):3d} | "
          f"only this path right {len(only_x):3d} | neither {len(neither):3d}")
    print(f"  accuracy: VLM {acc_v:.0%}, this path {acc_x:.0%}, oracle {oracle:.0%}  "
          f"(gap over the better single path: {oracle - max(acc_v, acc_x):+.0%})")
    print(f"  median cost per query: always-VLM {st.median(cost_vlm):.2f} s, "
          f"oracle routing {st.median(cost_oracle):.2f} s")
    for q in ("descriptive", "reasoning"):
        sub = [i for i in ids if v[i]["qtype"] == q]
        ov = sum(1 for i in sub if v[i][KEY] and not x[i][KEY])
        ox = sum(1 for i in sub if x[i][KEY] and not v[i][KEY])
        print(f"  {q:<12} only VLM {ov:2d} | only this path {ox:2d}")
    print(f"  only this path right: {', '.join(only_x[:30]) or '-'}")
    print(f"  only VLM right:       {', '.join(only_v[:30]) or '-'}\n")

# ---------------------------------------------------------------------------
# Union over several paths
# ---------------------------------------------------------------------------
avail = {s: d for s, d in data.items() if d is not None}
ids = list(v)
for label, members in [("VLM + Paddle text (Qwen3-4B)", ["vlm", "paddle_4b"]),
                       ("VLM + Paddle text + Paddle text/image", ["vlm", "paddle_4b", "paddle_img"]),
                       ("all available paths", list(avail))]:
    members = [m for m in members if m in avail]
    anyright = sum(1 for i in ids if any(avail[m][i][KEY] for m in members if i in avail[m]))
    print(f"oracle over {label}: {anyright}/{len(ids)} questions have at least one right path")
print()

# ---------------------------------------------------------------------------
# Per-question sheet, for picking examples
# ---------------------------------------------------------------------------
cols = ["id", "qtype", "question", "gold"]
for short, _, _ in PATHS:
    if data[short] is not None:
        cols += [f"ok_{short}", f"pred_{short}"]
with open("outputs/oracle_questions.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for i in ids:
        row = [i, v[i]["qtype"], v[i]["question"], v[i]["gold"]]
        for short, _, _ in PATHS:
            if data[short] is not None:
                r = data[short].get(i)
                row += [int(bool(r[KEY])) if r else "", (r["pred"][:200].replace("\n", " ") if r else "")]
        w.writerow(row)
print("saved outputs/oracle_questions.csv (open in Excel; filter ok_vlm=1 and ok_paddle_4b=0 etc. to find examples)")