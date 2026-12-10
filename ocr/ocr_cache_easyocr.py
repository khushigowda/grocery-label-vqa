"""
Run EasyOCR (GPU) on every image in data/images and cache the result as JSON,
in the same format as the Paddle cache (text, mean_conf, n_boxes, ocr_time).

"""
import glob, json, os, time
import numpy as np
import torch
import easyocr
from PIL import Image

OUT = "ocr/cache_easyocr"
MAX_OCR_SIDE = 1600            # longest image side given to OCR
os.makedirs(OUT, exist_ok=True)

reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())


def run(path):
    """Downscale, run OCR, return (items, original_size, ocr_size).
    items = list of (box, text, confidence); box = 4 corner points [[x, y], ...]."""
    img = Image.open(path).convert("RGB")
    orig_size = img.size
    s = MAX_OCR_SIDE / max(img.size)
    if s < 1:                                   # only downscale, never upscale
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    items = [([[float(x), float(y)] for x, y in box], text, float(conf))
             for box, text, conf in reader.readtext(np.array(img))]
    return items, orig_size, img.size


def to_lines(items, y_tol=0.6):
    """Group boxes into lines by vertical position, then sort each line left to right.
    Two boxes share a line if their vertical centres differ by less than y_tol x box height."""
    boxes = []
    for box, text, conf in items:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        boxes.append(dict(text=text, conf=conf, x=min(xs),
                          yc=sum(ys) / len(ys), h=max(ys) - min(ys)))
    boxes.sort(key=lambda b: b["yc"])
    lines, cur = [], []
    for b in boxes:
        if cur and abs(b["yc"] - cur[-1]["yc"]) > y_tol * max(b["h"], cur[-1]["h"]):
            lines.append(cur)
            cur = []
        cur.append(b)
    if cur:
        lines.append(cur)
    return [sorted(l, key=lambda b: b["x"]) for l in lines]


files = sorted(glob.glob("data/images/*.png"))
if not files:
    raise SystemExit("No images found in data/images. Run data/prep_data.py first.")

run(files[0])   # warm-up call, so model loading isn't counted in the first image's time

for p in files:
    out = f"{OUT}/{os.path.basename(p)}.json"
    if os.path.exists(out):                     # skip images that are already cached
        continue
    if torch.cuda.is_available():
        torch.cuda.synchronize()                # wait for the GPU so the timer is accurate
    t = time.time()
    items, orig_size, ocr_size = run(p)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ocr_time = round(time.time() - t, 3)        # seconds of OCR for this image (includes the resize)
    lines = to_lines(items)
    n = sum(len(l) for l in lines)
    json.dump(dict(
        text="\n".join("  ".join(b["text"] for b in l) for l in lines),
        mean_conf=sum(b["conf"] for l in lines for b in l) / max(1, n),
        n_boxes=n,
        ocr_time=ocr_time,
        orig_size=list(orig_size),
        ocr_size=list(ocr_size),
        max_ocr_side=MAX_OCR_SIDE,
        engine="easyocr"),
        open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(p, n, "boxes", ocr_time, "s")

print("done:", len(os.listdir(OUT)), "files in", OUT)
print("device:", "GPU" if torch.cuda.is_available() else "CPU")