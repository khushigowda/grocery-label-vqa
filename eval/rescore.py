"""
Rescore baseline result files with the current eval/metrics.py
Corrected copies go to outputs/rescored/ ;

Manual judgements live in outputs/overrides.json as {"<id>|<exact prediction>": 0 or 1}
and are applied last. Each row keeps:
  correct_auto     the metric's verdict
  manual_override  True if a human decision replaced it

Usage (from the repo root):
  python eval/rescore.py "outputs/*_nutritionqa*.json"
"""
import glob, json, os, re, sys

sys.path.append("eval")
import metrics

pattern = sys.argv[1] if len(sys.argv) > 1 else "outputs/*_nutritionqa*.json"

# skip smoke-test files (..._n5.json); files in subfolders such as outputs/old are not matched
paths = [p for p in sorted(glob.glob(pattern)) if not re.search(r"_n\d+\.json$", p)]
if not paths:
    sys.exit(f"No result files match: {pattern}")

overrides = {}
if os.path.exists("outputs/overrides.json"):
    overrides = json.load(open("outputs/overrides.json", encoding="utf-8"))
print(f"{len(paths)} result files, {len(overrides)} override entries")

os.makedirs("outputs/rescored", exist_ok=True)
used = set()

for path in paths:
    rows = json.load(open(path, encoding="utf-8"))
    changed, n_over = [], 0
    for r in rows:
        old = r.get("correct")

        # recompute all scores from pred and gold with the current metric rules
        r["em"] = metrics.em(r["pred"], r["gold"])
        r["f1"] = metrics.f1(r["pred"], r["gold"])
        r["contains"] = metrics.contains(r["pred"], r["gold"])
        r["correct_auto"] = metrics.correct(r["pred"], r["gold"])
        r["correct"] = r["correct_auto"]
        r["manual_override"] = False

        # a human decision for this exact question id and prediction text wins
        key = f"{r['id']}|{r['pred']}"
        if key in overrides:
            r["correct"] = float(overrides[key])
            r["manual_override"] = True
            n_over += 1
            used.add(key)

        if old is not None and old != r["correct"]:
            changed.append((r["id"], old, r["correct"], r["pred"][:45], r["gold"]))

    out = os.path.join("outputs", "rescored", os.path.basename(path))
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print(f"\n{os.path.basename(path)}  correct = {sum(r['correct'] for r in rows):.0f}/{len(rows)}  "
          f"({len(changed)} rows changed, {n_over} manual overrides)")
    for i, o, nw, p, g in changed:
        print(f"   {i}: {o:.0f} -> {nw:.0f} | pred={p!r} | gold={g!r}")

unused = [k for k in overrides if k not in used]
if unused:
    print("\noverride keys that matched no row (check the exact prediction text):")
    for k in unused:
        print("  ", k[:110])