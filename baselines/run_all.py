"""
Run all 7 baseline runs one after the other (the GPU holds only one model at a time).

  python baselines/run_all.py --n 3     # smoke test: 3 questions per run, no files skipped
  python baselines/run_all.py           # full runs; runs whose result file already exists are skipped
  python baselines/run_all.py --force   # rerun everything (overwrites existing result files)

Output goes to outputs/*.json and the full console output is appended to outputs/run_log.txt.
A failed run does not stop the others. A result file made with an OLD prompt stops the script
(move it to outputs/old_prompt_v1 first), so stale results cannot be mistaken for new ones.
"""
import argparse, json, os, subprocess, sys, time

PY = sys.executable
EASY, PADDLE = "ocr/cache_easyocr", "ocr/cache_paddle"
TEXT = "Qwen/Qwen3-4B-Instruct-2507"
VL = "Qwen/Qwen3-VL-4B-Instruct"
MAX_SIDE = 1280                                  # must match the default in run_baselines.py

# (mode, ocr cache, separate text model)
RUNS = [
    ("vlm",     None,   None),
    ("ocr_vlm", EASY,   None),
    ("ocr_llm", EASY,   TEXT),
    ("ocr_llm", EASY,   None),
    ("ocr_vlm", PADDLE, None),
    ("ocr_llm", PADDLE, TEXT),
    ("ocr_llm", PADDLE, None),
]

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=None, help="smoke test: only the first N questions")
ap.add_argument("--force", action="store_true", help="rerun even if the result file exists")
args = ap.parse_args()


def out_name(mode, ocr_dir, text_model):
    """Result file name, built exactly like run_baselines.py builds it."""
    engine = "noocr" if mode == "vlm" else os.path.basename(ocr_dir).replace("cache_", "")
    model = (text_model or VL).split("/")[-1]
    size = f"_s{MAX_SIDE}" if mode in ("vlm", "ocr_vlm") else ""
    return f"outputs/{mode}_{engine}_{model}_nutritionqa{size}.json"


# pre-flight: stale result files from an old prompt must not be mistaken for new ones
for mode, d, t in RUNS:
    f = out_name(mode, d, t)
    if args.n is None and os.path.exists(f):
        first = json.load(open(f, encoding="utf-8"))[0]
        expected = "ocr" if mode == "ocr_llm" else "image"
        if first.get("prompt") != expected:
            sys.exit(f"STALE result file (old prompt): {f}\n"
                     f"Move it to outputs/old_prompt_v1 first, then run this script again.")

os.makedirs("outputs", exist_ok=True)
status = []
t_all = time.time()
for i, (mode, d, t) in enumerate(RUNS, 1):
    f = out_name(mode, d, t)
    label = f"{i}/{len(RUNS)} {mode} | {os.path.basename(d) if d else 'no OCR'} | {(t or VL).split('/')[-1]}"
    if args.n is None and os.path.exists(f) and not args.force:
        print(f"\n=== SKIP {label} (result exists) ===")
        status.append((label, "skipped", 0))
        continue

    cmd = [PY, "baselines/run_baselines.py", mode]
    if d:
        cmd += ["--ocr_dir", d]
    if t:
        cmd += ["--text_model", t]
    if args.n:
        cmd += ["--n", str(args.n)]

    print(f"\n=== RUN {label} ===\n{' '.join(cmd)}")
    t0 = time.time()
    with open("outputs/run_log.txt", "a", encoding="utf-8") as log:
        log.write(f"\n\n=== {label} | {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        for line in p.stdout:
            print(line, end="")
            log.write(line)
        p.wait()
    mins = (time.time() - t0) / 60
    status.append((label, "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode})", mins))

print("\n\n===== SUMMARY =====")
for label, s, m in status:
    print(f"{s:<18}{m:6.1f} min   {label}")
print(f"total {(time.time() - t_all) / 60:.1f} min")
print("Next: gpy eval/audit.py  ->  gpy eval/rescore.py \"outputs/*_nutritionqa*.json\"  ->  gpy eval/summarize.py")