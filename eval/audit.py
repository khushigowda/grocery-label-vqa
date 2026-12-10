"""
Find predictions the metric may score unfairly, across ALL baseline result files.

  python eval/audit.py                              # writes outputs/audit.csv
  (open audit.csv, fill the `decision` column with 1 = correct or 0 = wrong, leave others blank)
  python eval/audit.py --apply outputs/audit.csv    # MERGES your decisions into outputs/overrides.json
                                                    # (existing entries are kept; a new decision
                                                    #  for the same key replaces the old one)
"""
import csv, glob, json, os, re, sys

sys.path.append("eval")
import metrics

OVERRIDES = "outputs/overrides.json"

if len(sys.argv) > 2 and sys.argv[1] == "--apply":
    over = json.load(open(OVERRIDES, encoding="utf-8")) if os.path.exists(OVERRIDES) else {}
    before = len(over)
    new = 0
    for row in csv.DictReader(open(sys.argv[2], encoding="utf-8-sig")):
        if row["decision"].strip() in ("0", "1"):
            key = f"{row['id']}|{row['pred']}"
            new += key not in over
            over[key] = int(row["decision"])
    if os.path.exists(OVERRIDES):                                  # keep a backup of the previous file
        os.replace(OVERRIDES, OVERRIDES.replace(".json", "_backup.json"))
    json.dump(over, open(OVERRIDES, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{before} existing overrides kept, {new} new, {len(over)} total in {OVERRIDES}")
    sys.exit()

paths = [p for p in sorted(glob.glob("outputs/*_nutritionqa*.json")) if not re.search(r"_n\d+\.json$", p)]
if not paths:
    sys.exit("No result files found in outputs/.")

YN = re.compile(r"\b(yes|no)\b")
existing = json.load(open(OVERRIDES, encoding="utf-8")) if os.path.exists(OVERRIDES) else {}
items = {}
for path in paths:
    run = os.path.basename(path).split("_nutritionqa")[0]
    for r in json.load(open(path, encoding="utf-8")):
        pred, gold = r["pred"], r["gold"]
        if f"{r['id']}|{pred}" in existing:        # already decided: do not ask again
            continue
        p, flags = metrics.norm(pred), []
        auto = metrics.correct(pred, gold)
        if auto != metrics.contains(pred, gold):
            flags.append("correct differs from contains")
        rest = re.sub(r"not stated( on( the)? label)?", "", p).strip()
        if metrics._is_abstention(pred) and rest:
            flags.append("abstention plus other text")
        if metrics.norm(gold) in ("yes", "no") and not YN.search(p) and not metrics._is_abstention(pred):
            flags.append("yes/no gold, no yes/no word")
        if len(metrics._numbers(pred)) >= 3:
            flags.append("3+ numbers in prediction")
        gn = metrics._numbers(gold)
        if len(gn) == 1 and metrics._GOLD_NUMERIC.fullmatch(str(gold).strip().lower()):
            gv, gu = gn[0]
            for v, u in metrics._numbers(pred):
                if gv and v != gv and abs(v - gv) <= 0.05 * abs(gv):
                    flags.append("near miss (within 5%)")
                if v == gv and u and gu and u != gu:
                    flags.append("unit mismatch")
        if len(pred) > 80:
            flags.append("long answer")
        if flags:
            key = (r["id"], pred)
            it = items.setdefault(key, dict(id=r["id"], question=r["question"], gold=gold, pred=pred,
                                            auto=auto, flags=set(), runs=set()))
            it["flags"].update(flags)
            it["runs"].add(run)

rows = sorted(items.values(), key=lambda d: d["id"])
with open("outputs/audit.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["id", "question", "gold", "pred", "auto", "flags", "runs", "decision"])
    for d in rows:
        w.writerow([d["id"], d["question"], d["gold"], d["pred"], int(d["auto"]),
                    "; ".join(sorted(d["flags"])), "; ".join(sorted(d["runs"])), ""])
print(len(rows), "questionable (question, prediction) pairs written to outputs/audit.csv "
      f"({len(existing)} already-decided overrides were skipped)")