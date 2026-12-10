import json, os
from datasets import load_dataset

ds = load_dataset("yyupenn/NutritionQA", cache_dir="data/hf_cache")["test"]

os.makedirs("data/images", exist_ok=True)
rows = []
for i, ex in enumerate(ds):
    path = f"data/images/{i:03d}.png"
    ex["image"].convert("RGB").save(path)
    for qtype, qk, ak in (("descriptive", "descriptive_q", "descriptive_a"),
                          ("reasoning", "reasoning_q", "reasoning_a")):
        if ex[qk]:
            rows.append(dict(id=f"{i:03d}_{qtype[:3]}", image_path=path,
                             question=ex[qk], gold=str(ex[ak]), qtype=qtype))

with open("data/nutritionqa.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(len(rows), "QA pairs written")      # expect 100
print(len(os.listdir("data/images")), "images")   # expect 50
print(json.dumps(rows[0], indent=1))
print(json.dumps(rows[1], indent=1))