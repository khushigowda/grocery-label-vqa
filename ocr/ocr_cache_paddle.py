"""
Run PaddleOCR on every image in data/images and cache the result as JSON.
Each cache file holds: text (layout-grouped lines), mean_conf, n_boxes, ocr_time,
the original and OCR image sizes, and the engine name.

Run in the paddle-ocr env, from the repo root:
  python ocr/ocr_cache_paddle.py

"""
import os

# These settings must be set BEFORE paddleocr is imported.
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"   # skip the slow connectivity check
os.environ["FLAGS_use_mkldnn"] = "0"                           # oneDNN crashed on the CPU backend

import glob, json, time
import numpy as np
from PIL import Image
import paddle
import paddleocr
from paddleocr import PaddleOCR

OUT = "ocr/cache_paddle"
TMP = "ocr/_tmp.png"            # resized copy handed to PaddleOCR (add to .gitignore)
MAX_OCR_SIDE = 1600             # longest side given to OCR: lower = faster, but small print suffers
os.makedirs(OUT, exist_ok=True)

print("paddle", paddle.__version__, "| paddleocr", paddleocr.__version__,
      "| compiled with CUDA:", paddle.device.is_compiled_with_cuda())


V3 = int(paddleocr.__version__.split(".")[0]) >= 3
WANT_GPU = paddle.device.is_compiled_with_cuda()


def make_ocr():
    """Create the OCR object, trying the most specific argument set first."""
    if V3:
        attempts = []
        if WANT_GPU:
            attempts.append(dict(device="gpu:0", enable_mkldnn=False,
                                 use_doc_orientation_classify=False,
                                 use_doc_unwarping=False, use_textline_orientation=True))
            attempts.append(dict(device="gpu:0"))
        attempts.append(dict(enable_mkldnn=False, use_doc_orientation_classify=False,
                             use_doc_unwarping=False, use_textline_orientation=True))
        attempts.append(dict())
    else:
        attempts = [dict(use_angle_cls=True, use_gpu=WANT_GPU), dict(use_angle_cls=True)]
    last = None
    for kw in attempts:
        try:
            engine = PaddleOCR(lang="en", **kw)
            print("PaddleOCR created with:", kw)
            return engine
        except (TypeError, ValueError) as e:       # argument names differ between releases
            print("rejected", kw, "->", e)
            last = e
    raise last


ocr = make_ocr()
print("active paddle device:", paddle.device.get_device())
ENGINE_NAME = "paddleocr-gpu" if "gpu" in paddle.device.get_device() else "paddleocr-cpu"


def run(path):
    """Downscale the image, run OCR, and return (items, original_size, ocr_size).
    items is a list of (box, text, confidence); box is 4 corner points [[x, y], ...]
    in the DOWNSCALED image, which is fine for line grouping."""
    img = Image.open(path).convert("RGB")
    orig_size = img.size
    s = MAX_OCR_SIDE / max(img.size)
    if s < 1:                                   # only downscale, never upscale
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    img.save(TMP)

    items = []
    if V3:
        for res in ocr.predict(TMP):
            texts, scores = res["rec_texts"], res["rec_scores"]
            polys = res["rec_polys"] if "rec_polys" in res else res["dt_polys"]
            items += [(np.array(p).tolist(), t, float(sc))
                      for p, t, sc in zip(polys, texts, scores)]
    else:
        out = ocr.ocr(TMP, cls=True)[0] or []
        items = [(b, t, float(c)) for b, (t, c) in out]
    return items, orig_size, img.size


def to_lines(items, y_tol=0.6):
    """Group boxes into text lines by vertical position, then sort each line left to right.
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
    t = time.time()
    items, orig_size, ocr_size = run(p)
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
        engine=ENGINE_NAME),
        open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(p, n, "boxes", ocr_time, "s")

if os.path.exists(TMP):
    os.remove(TMP)
print("done:", len(os.listdir(OUT)), "files in", OUT)