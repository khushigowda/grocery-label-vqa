"""
How often is the gold answer present in the OCR text?  (OCR-level diagnostic)

For each question whose gold answer is printed on the label (a number or a word), check whether it
appears in the cached OCR text of that image. Yes/No, "Not stated" and computed answers cannot be
checked this way and are skipped (reasoning questions are skipped unless --include_reasoning).

  python eval/ocr_recall.py ocr/cache_easyocr
  python eval/ocr_recall.py ocr/cache_paddle
  python eval/ocr_recall.py ocr/cache_easyocr --results outputs/rescored/ocr_llm_easyocr_Qwen3-4B-Instruct-2507_nutritionqa.json

With --results, wrong answers are split into:
  gold NOT in the OCR text  -> OCR failure (the model could not have answered correctly)
  gold IN the OCR text      -> reading/reasoning failure (wrong row, wrong value, or abstention)

Limit: the gold value may appear in the text next to a different label, so "present" is an upper bound.
"""
import argparse, json, os, re, sys

sys.path.append("eval")
import metrics

ap = argparse.ArgumentParser()
ap.add_argument("ocr_dir", help="OCR cache folder, e.g. ocr/cache_easyocr")
ap.add_argument("--data", default="data/nutritionqa.jsonl")
ap.add_argument("--results", default=None, help="rescored result json, to split wrong answers by cause")
ap.add_argument("--include_reasoning", action="store_true", help="also check reasoning questions")
args = ap.parse_args()


def gold_in_text(gold, text):
    """True/False if the gold can be looked for in the OCR text, None if it cannot be checked."""
    t = text.lower()
    g = str(gold).strip().lower()
    if g in ("yes", "no") or "not stated" in g:
        return None
    nums = re.findall(r"\d+(?:\.\d+)?", g)
    if len(nums) == 1 and re.fullmatch(r"[\d.,]+\s*[a-zµ%]*", g):          # numeric answer
        return bool(re.search(r"(?<![\d.])" + re.escape(nums[0]) + r"(?!\d)", t))
    if len(g) == 2 and g.upper() in metrics.STATES:                        # state abbreviation: look for the name too
        return g in t.split() or metrics.STATES[g.upper()] in t
    return metrics.canon(metrics.norm(g)) in metrics.canon(metrics.norm(t))   # word or phrase


questions = [json.loads(l) for l in open(args.data, encoding="utf-8")]
if not args.include_reasoning:
    questions = [q for q in questions if q["qtype"] == "descriptive"]

wrong_ids = None
if args.results:
    res = {r["id"]: r for r in json.load(open(args.results, encoding="utf-8"))}
    wrong_ids = {i for i, r in res.items() if not r["correct"]}

found = missing = skipped = 0
missing_rows, found_wrong, missing_wrong = [], 0, 0
for q in questions:
    p = f"{args.ocr_dir}/{os.path.basename(q['image_path'])}.json"
    if not os.path.exists(p):
        sys.exit(f"Missing OCR cache file: {p}")
    ocr = json.load(open(p, encoding="utf-8"))
    present = gold_in_text(q["gold"], ocr["text"])
    if present is None:
        skipped += 1
        continue
    if present:
        found += 1
    else:
        missing += 1
        missing_rows.append((q["id"], q["gold"]))
    if wrong_ids is not None and q["id"] in wrong_ids:
        if present:
            found_wrong += 1
        else:
            missing_wrong += 1

n = found + missing
print(f"OCR cache: {args.ocr_dir}")
print(f"checkable questions: {n}   (skipped as not checkable: {skipped})")
print(f"gold present in OCR text: {found}/{n} ({found / n:.0%})")
print("gold missing from OCR text:", ", ".join(f"{i} ({g})" for i, g in missing_rows) or "none")
if wrong_ids is not None:
    print(f"\nwrong answers in {os.path.basename(args.results)} (checkable questions only):")
    print(f"  gold NOT in OCR text (OCR failure):          {missing_wrong}")
    print(f"  gold IN OCR text (reading/reasoning failure): {found_wrong}")