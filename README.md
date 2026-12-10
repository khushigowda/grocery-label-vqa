# Visual Question Answering for Grocery Product Labels
 
Document AI project. Zero-shot question answering on grocery label photos:
should we read the label with OCR and answer from the text, or send the image to a vision-language model?
 
## What is in this repo
Three baselines on NutritionQA (50 label images, 2 questions each, 100 question-answer pairs):
 
| Name | Input to the model |
|---|---|
| `vlm` | image + question |
| `ocr_llm` | OCR text + question (text-only model) |
| `ocr_vlm` | OCR text + image + question |
 
Models: Qwen3-VL-4B-Instruct (4-bit) and Qwen3-4B-Instruct-2507. OCR: PaddleOCR and EasyOCR.
Scoring has an automatic metric and a manual check (`outputs/overrides.json`), so every result is reported both ways.
 
## Two environments
| Environment | File | Used by |
|---|---|---|
| `grocery-label` | `requirements.txt` | everything except Paddle OCR |
| `paddle-ocr` | `requirements-ocr.txt` | `ocr/ocr_cache_paddle.py` only |
 
Tested with Python 3.10 on Windows, RTX 4060 (8 GB), CUDA 12.4 wheels.
 
## How to reproduce
1. Data: `python data/prep_data.py` (downloads NutritionQA from Hugging Face).
2. OCR cache (already included in `ocr/`):
   - EasyOCR, in `grocery-label`: `python ocr/ocr_cache_easyocr.py`
   - PaddleOCR, in `paddle-ocr`: `python ocr/ocr_cache_paddle.py`
3. Baselines (7 runs): `python baselines/run_all.py`  (`--n 3` for a smoke test)
4. Scoring and figures:
   - `python eval/rescore.py`: applies the manual overrides
   - `python eval/summarize.py`: writes `outputs/results_table.csv`
   - `python eval/oracle.py`: per-question oracle over all paths
   - `python eval/make_figures.py` and `python eval/plot_cost.py`
5. Manual verification: `python eval/audit.py`, fill the `decision` column, then `python eval/audit.py --apply outputs/audit.csv`
6. OCR diagnostic: `python eval/ocr_recall.py ocr/cache_paddle`
 
Check each script's docstring for its exact arguments.
 
## Results
See `outputs/results_table.csv` and `outputs/figures/`. Predictions of all runs are in `outputs/*_nutritionqa*.json`.
 
Caveats: the OCR-text prompt allows calculation, the image prompts do not; generation is capped at 128 new tokens;
100 questions means differences of a few points are not significant.
 
## Planned
- Cost-aware path router (OCR and image diagnostics in, LLM or VLM out), compared with always-VLM, always-LLM, cascade and oracle
- Custom English question set (ingredients, allergens, storage, unanswerable questions)
- OCR diagnostics on the Food Packaging OCR dataset (optional)
- Generalization check on FoodLabel images (optional)
 