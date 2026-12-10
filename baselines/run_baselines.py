"""
Baseline runner for grocery-label VQA on NutritionQA (or any jsonl in the same schema).

Baselines:
  vlm      Baseline 2: image + question                      (VLM, no OCR)
  ocr_llm  Baseline 1: OCR text + question                   (model never sees the image)
  ocr_vlm  Baseline 3: image + OCR text + question           (VLM)

For ocr_llm there are two model variants:
  - default:           the SAME Qwen3-VL weights used as a text-only model
  - --text_model NAME: a separate text-only LLM from Hugging Face

Two instructions, chosen by mode (same wording for every question):
  vlm, ocr_vlm  ->  IMAGE prompt  (answer from the label, may calculate)
  ocr_llm       ->  OCR prompt    (answer from the OCR text, may calculate)

Every question is logged with: prediction, latency, input tokens, OCR time, and scores.
Latency covers the model call only. For the OCR path, one query costs ocr_time + latency.

Usage (from the repo root):
  python baselines/run_baselines.py vlm --n 5
  python baselines/run_baselines.py vlm
  python baselines/run_baselines.py ocr_vlm --ocr_dir ocr/cache_easyocr
  python baselines/run_baselines.py ocr_llm --ocr_dir ocr/cache_easyocr --text_model Qwen/Qwen3-4B-Instruct-2507
  python baselines/run_baselines.py ocr_llm --ocr_dir ocr/cache_easyocr
"""
import argparse, json, os, sys, time
import torch
from PIL import Image
from transformers import (Qwen3VLForConditionalGeneration, AutoProcessor,
                          AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   

# metrics.py lives in eval/, so add that folder to the import path
sys.path.append("eval")
from metrics import em, f1, contains
try:
    from metrics import correct          # answer-type-aware metric
except ImportError:
    correct = contains                   # fall back so the script still runs

# ----------------------------------------------------------------------------
# Command-line arguments
# ----------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["vlm", "ocr_llm", "ocr_vlm"])           # which baseline to run
ap.add_argument("--n", type=int, default=None,                           # limit for smoke tests
                help="first N questions only (smoke test)")
ap.add_argument("--data", default="data/nutritionqa.jsonl")              # input QA file
ap.add_argument("--ocr_dir", default="ocr/cache_easyocr")                # folder with cached OCR JSONs
ap.add_argument("--max_side", type=int, default=1280)                    # longest image side in pixels (VLM)
ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")          # VLM name on Hugging Face
ap.add_argument("--text_model", default=None,                            # optional separate text LLM
                help="separate text-only LLM, used only with mode ocr_llm")
args = ap.parse_args()

# ----------------------------------------------------------------------------
# Instructions (fixed; the same wording is used for every question)
# ----------------------------------------------------------------------------
# "ONLY information on the label/text" is the hallucination control.
# "Not stated on the label." is the agreed abstention string.

# For vlm and ocr_vlm: the model can see the label image
PROMPT_IMAGE = ("You are answering questions about a grocery product label. "
                "Answer using ONLY information visible on the label. "
                "You may combine or calculate with values from the label. "
                "If the answer is not stated, reply 'Not stated on the label.' "
                "Give only the final answer, as short as possible.")

# For ocr_llm: the model only sees the OCR text
PROMPT_OCR = ("You are answering questions about a grocery product label. "
              "You are given the text that an OCR system read from a photo of the label. "
              "The text may contain recognition errors, and values may be separated from "
              "their labels or split over several lines. "
              "Use only the information available in this text to answer the question. "
              "You may combine or calculate with values from the text. "
              "If the information needed is not in the text, reply 'Not stated on the label.' "
              "Give only the final answer, as short as possible.")

PROMPT_NAME = "ocr" if args.mode == "ocr_llm" else "image"
ACTIVE_PROMPT = PROMPT_OCR if args.mode == "ocr_llm" else PROMPT_IMAGE

# ----------------------------------------------------------------------------
# Model loading (4-bit so it fits on an 8 GB laptop GPU)
# ----------------------------------------------------------------------------
bnb = BitsAndBytesConfig(
    load_in_4bit=True,                       # store weights in 4 bits
    bnb_4bit_quant_type="nf4",               # normalised-float-4, the usual choice
    bnb_4bit_compute_dtype=torch.float16)    # do the arithmetic in fp16

# A separate text LLM is only used for the ocr_llm baseline when --text_model is given
USE_TEXT_LLM = args.mode == "ocr_llm" and args.text_model is not None
MODEL_NAME = args.text_model if USE_TEXT_LLM else args.model

if USE_TEXT_LLM:
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb, device_map="auto")
else:
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, quantization_config=bnb, device_map="auto")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

# OCR engine name, taken from the cache folder (ocr/cache_easyocr -> "easyocr")
engine = os.path.basename(args.ocr_dir).replace("cache_", "") if args.mode != "vlm" else "noocr"


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def load_image(path):
    """Open an image and shrink it so its longest side is at most --max_side.
    The size controls how many visual tokens the VLM gets (memory and speed)."""
    img = Image.open(path).convert("RGB")
    s = args.max_side / max(img.size)
    if s < 1:  # only downscale, never upscale
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img


def load_ocr(ex):
    """Read the cached OCR result for this question's image.
    The cache file name is the image file name + '.json'. We stop with a clear
    message if it is missing, instead of crashing later with a confusing error."""
    p = f"{args.ocr_dir}/{os.path.basename(ex['image_path'])}.json"
    if not os.path.exists(p):
        sys.exit(f"Missing OCR cache: {p}. Run the OCR script first.")
    return json.load(open(p, encoding="utf-8"))


def build_content(ex, ocr):
    """Build the user message for the chosen VLM-weights baseline.
    This is where vlm, ocr_llm (same weights) and ocr_vlm differ."""
    q = f"Question: {ex['question']}"
    if args.mode == "vlm":
        # Baseline 2: image + question, no OCR text
        return [{"type": "image", "image": load_image(ex["image_path"])},
                {"type": "text", "text": f"{ACTIVE_PROMPT}\n\n{q}"}]
    if args.mode == "ocr_llm":
        # Baseline 1 (same weights): OCR text + question, no image
        return [{"type": "text",
                 "text": f"{ACTIVE_PROMPT}\n\nOCR text of the label:\n{ocr['text']}\n\n{q}"}]
    # Baseline 3 (ocr_vlm): image + OCR text + question.
    # The heading warns that OCR may be wrong so the model can cross-check the image.
    return [{"type": "image", "image": load_image(ex["image_path"])},
            {"type": "text",
             "text": f"{ACTIVE_PROMPT}\n\nOCR text (may contain errors):\n{ocr['text']}\n\n{q}"}]


def predict(ex, ocr):
    """Run the model on one question. Returns (answer_text, number_of_input_tokens)."""
    if USE_TEXT_LLM:
        # Separate text-only LLM: plain text prompt, no image processing
        msg = (f"{ACTIVE_PROMPT}\n\nOCR text of the label:\n{ocr['text']}\n\n"
               f"Question: {ex['question']}")
        text = tok.apply_chat_template([{"role": "user", "content": msg}],
                                       tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        n_tokens = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        return tok.decode(out[0, n_tokens:], skip_special_tokens=True).strip(), n_tokens

    # VLM weights (used with or without the image depending on the mode)
    msgs = [{"role": "user", "content": build_content(ex, ocr)}]
    # Turns messages (and the image, if any) into model-ready tensors on the GPU
    inputs = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(model.device)
    n_tokens = int(inputs["input_ids"].shape[1])   # prompt length incl. image tokens (cost metric)
    with torch.no_grad():
        # Greedy decoding (do_sample=False) so runs are reproducible
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    # Drop the prompt tokens; keep only the newly generated answer
    text = processor.batch_decode(out[:, n_tokens:], skip_special_tokens=True)[0].strip()
    return text, n_tokens


# ----------------------------------------------------------------------------
# Main loop: run every question and score it against the gold answer
# ----------------------------------------------------------------------------
data = [json.loads(l) for l in open(args.data, encoding="utf-8")]
data = data[:args.n] if args.n else data

res = []
for ex in data:
    ocr = load_ocr(ex) if args.mode != "vlm" else {}   # the VLM-only baseline needs no OCR
    torch.cuda.synchronize()                           # wait for the GPU so the timer is accurate
    t = time.time()
    pred, n_tokens = predict(ex, ocr)
    torch.cuda.synchronize()
    res.append(dict(
        **ex,                                          # keep id, question, gold, qtype, ...
        pred=pred,
        model=MODEL_NAME,                              # which weights produced this answer
        ocr_engine=engine,                             # which OCR cache was used ("noocr" for vlm)
        prompt=PROMPT_NAME,                            # instruction used: "image" or "ocr"
        latency=round(time.time() - t, 3),             # seconds for this question (model call only)
        n_tokens=n_tokens,                             # input tokens (cost metric)
        ocr_time=ocr.get("ocr_time"),                  # OCR seconds for this image, from the cache
        em=em(pred, ex["gold"]),                       # exact match after normalisation
        f1=f1(pred, ex["gold"]),                       # token-level F1
        contains=contains(pred, ex["gold"]),           # gold appears inside the prediction (lenient)
        correct=correct(pred, ex["gold"])))            # answer-type-aware match
    print(ex["id"], "| pred:", pred[:70], "| gold:", ex["gold"][:30])

# ----------------------------------------------------------------------------
# Save the per-question log. The file name contains mode, OCR engine, model, data file
# and the image size (image modes only), so different runs never overwrite each other.
# ----------------------------------------------------------------------------
os.makedirs("outputs", exist_ok=True)
stem = os.path.splitext(os.path.basename(args.data))[0]
size_tag = f"_s{args.max_side}" if args.mode in ("vlm", "ocr_vlm") else ""
out = (f"outputs/{args.mode}_{engine}_{MODEL_NAME.split('/')[-1]}_{stem}{size_tag}"
       + (f"_n{args.n}" if args.n else "") + ".json")
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ----------------------------------------------------------------------------
# Summary: averages overall and for each question type
# ----------------------------------------------------------------------------
print("\nsaved:", out)
print("peak GPU memory (GB):", round(torch.cuda.max_memory_allocated() / 1e9, 2))
for k in ("em", "f1", "contains", "correct", "latency", "n_tokens"):
    print(k, round(sum(r[k] for r in res) / len(res), 3))
ocr_times = [r["ocr_time"] for r in res if r["ocr_time"] is not None]
if ocr_times:
    print("ocr_time (mean, s):", round(sum(ocr_times) / len(ocr_times), 3))
for qt in ("descriptive", "reasoning"):
    sub = [r for r in res if r["qtype"] == qt]
    if sub:
        print(qt, "correct:", round(sum(r["correct"] for r in sub) / len(sub), 3))