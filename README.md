# Bangla-English QA Lab (conda edition)

Train, ask and compare **eight small language models** on your mixed Bangla/English question-answer data, each in **four modes**: raw, fine-tuned (LoRA/QLoRA), RAG + raw and RAG + fine-tuned. One Python backend powers a **web app** and an **Electron desktop app**. Every training run, answer, comparison and benchmark comes with **measured key takeaways**.

| Key | Model | Size | 16-bit / 4-bit memory |
|---|---|---:|---:|
| `qwen3_06b` | `Qwen/Qwen3-0.6B` | 0.6B | 2.1 / 1.2 GB |
| `gemma3_1b` | `google/gemma-3-1b-it` (gated: accept licence, `hf auth login`) | 1B | 3.0 / 1.6 GB |
| `qwen25_15b` | `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | 4.1 / 1.9 GB |
| `qwen3_17b` | `Qwen/Qwen3-1.7B` | 1.7B | 4.5 / 2.1 GB |
| `llama32_3b` | `meta-llama/Llama-3.2-3B-Instruct` (gated: accept licence, `hf auth login`) | 3.2B | 7.8 / 3.2 GB |
| `phi4_mini` | `microsoft/Phi-4-mini-instruct` (MIT) | 3.8B | 9.2 / 3.6 GB |
| `qwen3_4b` | `Qwen/Qwen3-4B` | 4B | 9.6 / 3.8 GB |
| `mistral_7b` | `mistralai/Mistral-7B-Instruct-v0.3` (Apache-2.0) | 7.2B | 16.6 / 6.2 GB |

Memory figures are approximate weight sizes for inference; training needs extra room. On GPUs under 16 GB, use 4-bit (QLoRA) for Mistral 7B.

"Raw" means the published instruction checkpoint without adaptation to your data.

## What's new in 1.2

- **Eight models:** Llama 3.2 3B, Phi-4-mini and Mistral 7B join the original five. LoRA targets adapt to each architecture (Phi fuses its projections), Llama's chat template gets a fixed date so training and inference prompts never drift apart.
- **Any file layout:** CSV (comma, semicolon, tab, pipe; UTF-8 or UTF-16), XLSX, JSON and JSONL with any column names, including Bangla headers, OpenAI `messages`, ShareGPT `conversations` and Alpaca `instruction/input/output`, are aligned to the `sample.json` fields automatically. The app shows the detected mapping with reasons and lets you change it; every dataset has a downloadable `aligned.json`. Missing final answers are read from clearly labelled last lines (`উত্তর: 5`, `x = 3`).
- **Mathematical scoring:** final answers are compared by value (`1/2` = `0.5` = `০.৫` = `50%`), with units (`100 cm` = `1 m`, `1 কিমি` = `1000 মিটার`), sets and `±`, and simple algebra (`2(x+1)` = `2x+2`). Arithmetic steps such as `2x = 11 − 5 = 6` are checked, and the predicted answer is substituted into the question's equation. The parser never uses `eval` and bounds size, depth and exponents.
- **Uncertainty:** every score has a 95% bootstrap confidence interval; every mode change (fine-tuning, RAG) gets a paired interval, win/loss counts and an exact sign test. Benchmarks can draw several samples per question (mean score, majority vote, pass@k). Import with different split seeds and **Combine reports** to see the spread across splits.
- **Queue, several GPUs, resume:** jobs queue and run in parallel, one per GPU (`BNQA_GPUS=0,1` to choose); a job can also span several GPUs. Train-all queues one job per model. Interrupted or cancelled training resumes from its last checkpoint (optionally every N steps); interrupted benchmarks resume without re-answering finished questions.
- **Streaming:** answers appear token by token in Ask and Compare.
- **Clean cancellation on every OS:** a cancel flag stops generation between tokens and runs normal Python clean-up, so runs are recorded as `cancelled` with their checkpoints kept, on Windows too.
- **Readable answers and formulas:** the prompt now asks for Bangla or English (measured from the question) and plain Unicode maths without LaTeX or `$`. Formulas that still appear are typeset with a bundled, offline KaTeX, in the app and in exported HTML reports; Markdown lists and bold render as in a chat app, and the final answer is shown as a chip. Adapters trained with 1.1 keep their original prompt.

**Still not verified automatically:** proofs, explanations and geometry reasoning, and questions that need diagrams (the lab stays text-only).

## What has been verified, and what has not

The application code was **executed end to end** with PyTorch 2.8.0, Transformers 4.56.2, PEFT 0.17.1 and Accelerate 1.10.1, using tiny random-weight stand-ins built from the real Qwen3, Qwen2, Gemma 3, Llama, Phi-3 and Mistral model classes, the real Qwen, Llama 3 and Phi-3 vocabularies and the official chat templates. Training (including cancel and resume from a checkpoint in a separate worker process), adapter reload, all four modes, streaming, the 32-combination benchmark, the web UI (in Chromium) and the desktop window all ran. 56 automated tests pass. The conda environment files and scripts were checked as described in `docs/VALIDATION.md` (conda itself could not be run in the build environment). Details: `docs/VALIDATION.md`.

**Not included:** the real model weights, adapters trained on your data, and any quality numbers. The stand-ins produce gibberish on purpose, so no result in this package says which model is best for Bangla math. You get those numbers by running the app on your dataset with a GPU.

## Quick start with conda

1. Install **Miniforge** from https://conda-forge.org/download/ (Miniconda/Anaconda also work) and open a new terminal. On Windows, use the **Miniforge Prompt**.
2. Create the environment from the project folder. Choose `cuda` (NVIDIA GPU, Linux/Windows), `cpu`, or `macos`:

```bash
bash scripts/conda_setup.sh cuda                                        # Linux / macOS
powershell -ExecutionPolicy Bypass -File scripts\conda_setup.ps1 -Profile cuda   # Windows
```

3. Start the app:

```bash
conda activate bnqa
python -m bnqa.cli doctor      # checks torch, CUDA, GPUs, active conda env
python -m bnqa.cli serve       # open http://127.0.0.1:8765
```

`bash scripts/start_web.sh` does the same without activating. For a look around without ML libraries: `conda env create -f conda/environment-demo.yml`, `conda activate bnqa-demo`, `python -m bnqa.cli serve --demo`.

| Environment file | For | PyTorch |
|---|---|---|
| `conda/environment-cuda.yml` | NVIDIA GPU, Linux or Windows | 2.8.0 + CUDA 12.6 wheel, bitsandbytes |
| `conda/environment-cpu.yml` | No GPU, Linux or Windows | 2.8.0 CPU wheel |
| `conda/environment-macos.yml` | macOS | 2.8.0 (CPU in this app) |
| `conda/environment-demo.yml` | Demo and data preparation only | none |

Conda supplies Python 3.11 and Node.js 22; pip inside the environment installs the pinned ML stack from PyPI and the official PyTorch wheel index. Only an NVIDIA driver supporting CUDA 12.6 is needed on GPU machines: no system CUDA toolkit.

**No GPU?** Open `notebooks/train_on_cloud_gpu.ipynb` in Google Colab or Kaggle (they use pip, not conda). It trains and benchmarks all eight models with QLoRA and downloads the workspace, which you then open locally:

```bash
conda activate bnqa
BNQA_HOME=/path/to/bnqa_workspace python -m bnqa.cli serve
```

## Workflow in the app

1. **Data**: import XLSX/JSON/JSONL/CSV/TSV with any column names: **Detect columns** shows how your fields map onto `Question_OCR`, `Answer_OCR`, `source_id`, `final_answer` and the rest, and you can change any of them. Rows from one exam stay in one split; the split seed is yours to choose. Build a BM25 or hybrid RAG index from the training split.
2. **Train**: one model, or all eight (queued, in parallel on several GPUs). Live progress bar with time left, loss chart, cancel and resume buttons, and takeaways such as overfitting, excluded long rows, how many more tokens Bangla costs than English, and trainable-parameter share.
3. **Ask**: pick model + mode for one answer (the model stays loaded, so follow-up questions are fast), or tick any cells of the 8 × 4 grid to answer one question side by side across models and modes. Answers stream in as they are generated and show formulas typeset.
4. **Benchmark**: tick cells of the grid, score them on the held-out test questions, optionally with several samples per question, read the heatmap with 95% intervals and the takeaways (best combination by mathematically checked final answers, effect of fine-tuning and RAG with paired intervals, sign tests and per-question better/worse/tied counts, per-script winners, speed/quality trade-off, language drift, truncation), and export HTML (with typeset formulas), CSV, Markdown or JSON. Interrupted benchmarks resume; reports from different split seeds can be combined.

## Desktop app

Node.js comes with the conda environment.

```bash
bash scripts/start_desktop.sh        # Windows: powershell -File scripts\start_desktop.ps1
```

Or manually: `conda activate bnqa`, `cd desktop`, `npm install`, `npm start` (`BNQA_DEMO=1` for the preview, `npm run smoke` for a launch-and-screenshot install check, `npm run dist` for an installer). Without `BNQA_PYTHON`, the app finds the conda environment named by `BNQA_CONDA_ENV` (default `bnqa`) in the active environment or the usual Miniforge/Miniconda/Anaconda folders.

Electron 44.5.0, electron-builder 26.15.3. On Linux displays without a GPU, add `--disable-gpu`. Set `BNQA_HOME` to share one workspace between web and desktop, or `BNQA_URL=http://127.0.0.1:8765` to attach the desktop to a running (e.g. SSH-tunnelled) backend.

## Command line

```bash
python -m bnqa.cli inspect data.csv                 # show the detected column mapping
python -m bnqa.cli prepare data.xlsx [--seed 7] [--latex plain] [--question COL --answer COL --final COL]
python -m bnqa.cli index     --config index.json
python -m bnqa.cli train     --config data/train_config.example.json
python -m bnqa.cli train_all --config data/train_config.example.json
python -m bnqa.cli chat      --config data/chat_config.example.json
python -m bnqa.cli compare   --config data/compare_config.example.json
python -m bnqa.cli benchmark --config data/benchmark_config.example.json   # "samples": 5 for self-consistency
python -m bnqa.cli resume_train     --config resume.json   # {"run": "run_..."}
python -m bnqa.cli resume_benchmark --config resume.json   # {"report": "report_..."}
python -m bnqa.cli combine          --config combine.json  # {"reports": ["report_a", "report_b"]}
```

stdout is always the JSON result; progress goes to stderr.

**Local or offline weights:** map model keys to folders in `<workspace>/model_paths.json` or `BNQA_MODEL_PATHS`:

```json
{"qwen3_06b": "/data/models/Qwen3-0.6B"}
```

## Tests

```bash
conda activate bnqa
python -m unittest discover -s tests -v                        # 48 tests, no model downloads
python tests/build_tiny_models.py /tmp/tiny                    # needs GitHub access once
BNQA_TEST_MODEL_PATHS=/tmp/tiny/model_paths.json python -m unittest tests.test_models -v
```

The second pair runs real Transformers/PEFT training and generation on the stand-ins, including a check that raw modes are numerically identical to the base model, streaming, LoRA on Phi's fused layers, and cancel-then-resume of a training run.

## Files

- `bnqa/`: import and column alignment (`schema.py`), retrieval, training, inference, maths checking (`mathcheck.py`, `mathtext.py`), statistics (`stats.py`), takeaways (`insights.py`), evaluation, local server with job queue.
- `web/`: browser UI (`render.js` renders answers and formulas; `vendor/katex/` is KaTeX 0.18.9, MIT licence). `desktop/`: Electron shell. `notebooks/`: cloud-GPU training notebook.
- `conda/`: environment files. `scripts/`: conda setup and launch scripts.
- `docs/User_Manual.*` (HTML, DOCX, MD): step-by-step user manual. `docs/Implementation_Guide.md` (and `.html`): technical guide. `docs/VALIDATION.md`: what was tested and how.
- `tests/`: unit, HTTP, takeaway and real-model tests plus the stand-in builder.

Single-user local software: keep the server on loopback and use SSH port forwarding for remote GPUs.
