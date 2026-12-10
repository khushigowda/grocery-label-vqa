"""
eval/examples.py
Export slide-ready examples from outputs/oracle_questions.csv.

For each category (text path right / VLM wrong, VLM right / text path wrong,
all wrong) it writes the question, gold answer, every path's prediction and
the Paddle OCR text. 

Run:  python eval/examples.py
Output: outputs/examples/examples.md  +  outputs/examples/<id>.png
"""
import argparse, json, shutil, sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # avoid cp1252 crashes on Windows

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="outputs/oracle_questions.csv")
ap.add_argument("--data", default="data/nutritionqa.jsonl")
ap.add_argument("--images", default="data/images")
ap.add_argument("--ocr_dir", default="ocr/cache_paddle")   # files look like 000.png.json
ap.add_argument("--out", default="outputs/examples")
ap.add_argument("--k", type=int, default=4)                # examples per category
args = ap.parse_args()

df = pd.read_csv(args.csv)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

# Display names: (CSV column suffix) -> name used in the talk
NAMES = {
    "vlm": "vlm",
    "paddle_4b": "ocr_llm (Paddle, Qwen3-4B text)",
    "paddle_vl": "ocr_llm (Paddle, VL weights, text only)",
    "paddle_img": "ocr_vlm (Paddle)",
    "easy_4b": "ocr_llm (EasyOCR, Qwen3-4B text)",
    "easy_vl": "ocr_llm (EasyOCR, VL weights, text only)",
    "easy_img": "ocr_vlm (EasyOCR)",
}

# Map question id -> image file name, e.g. "003_rea" -> "003.png"
img_of = {}
p = Path(args.data)
if p.exists():
    for line in p.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        qid = r.get("id") or r.get("qid")
        img = r.get("image") or r.get("image_path") or r.get("img")
        if qid and img:
            img_of[qid] = Path(img).name

def image_name(qid):
    """Image file name for a question id; falls back to '<number>.png'."""
    return img_of.get(qid, qid.split("_")[0] + ".png")

def find_ocr_text(qid):
    """Cached OCR text for this question's image (cache files are '<image name>.json')."""
    name = image_name(qid)                       # e.g. 003.png
    for cand in (Path(args.ocr_dir) / f"{name}.json",             # 003.png.json  (your layout)
                 Path(args.ocr_dir) / f"{Path(name).stem}.json"): # 003.json      (fallback)
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8")).get("text", "")
    return f"(OCR cache not found for {name} in {args.ocr_dir})"

v, p4, pv, pi = (df[f"ok_{c}"] for c in ("vlm", "paddle_4b", "paddle_vl", "paddle_img"))
cats = {
    "Text path right, VLM wrong":  df[(v == 0) & (p4 == 1) & (pv == 1)],
    "VLM right, text paths wrong": df[(v == 1) & (p4 == 0) & (pv == 0)],
    "All Paddle paths and VLM wrong": df[(v == 0) & (p4 == 0) & (pv == 0) & (pi == 0)],
}

lines = ["# Examples\n"]
for title, sub in cats.items():
    lines.append(f"\n## {title}  ({len(sub)} questions)\n")
    for _, r in sub.head(args.k).iterrows():
        lines.append(f"### {r['id']}  ({r['qtype']})")
        lines.append(f"**Q:** {r['question']}  \n**Gold:** {r['gold']}\n")
        for key, name in NAMES.items():
            mark = "OK " if r[f"ok_{key}"] == 1 else "WRONG"
            lines.append(f"- {name}: [{mark}] {r[f'pred_{key}']}")
        lines.append("\n**Paddle OCR text:**\n```\n" + find_ocr_text(r["id"])[:1500] + "\n```\n")
        src = Path(args.images) / image_name(r["id"])
        if src.is_file():
            shutil.copy(src, out / f"{r['id']}{src.suffix}")
            lines.append(f"![{r['id']}]({r['id']}{src.suffix})\n")

(out / "examples.md").write_text("\n".join(lines), encoding="utf-8")
print("wrote", out / "examples.md")