# Bangla-English QA Lab — Step-by-Step User Manual (conda edition)

Version 1.2 · conda edition · September 2026

## 1. Introduction

Bangla-English QA Lab is a local application for training and comparing small language models on question–answer data written in Bangla, English, or a mix of both. It was designed for worked mathematics solutions with OCR text, but works with any question–answer pairs.

The application lets you:

- import a question–answer file and split it into training, validation and test sets without leaking an exam across sets;
- fine-tune eight small open models (Qwen, Gemma, Llama, Phi, Mistral) with LoRA or QLoRA;
- answer questions in four modes: **Raw**, **Fine-tuned**, **RAG + raw** and **RAG + fine-tuned**;
- compare one question across any combination of models and modes, side by side;
- benchmark up to all 32 model–mode combinations on held-out questions, with mathematically checked answers and confidence intervals;
- read **key takeaways** computed from your own measurements at every stage, and export reports.

The same Python backend powers a **web app** (in your browser) and a **desktop app** (Electron). Your data and results stay on the computer running the backend.

### 1.1 The eight models

| Key | Hugging Face model | Size | Family | Licence | Memory 16-bit / 4-bit |
|---|---|---|---|---|---|
| `qwen3_06b` | Qwen/Qwen3-0.6B | 0.6B | Qwen3 | Apache-2.0 | 2.1 / 1.2 GB |
| `gemma3_1b` | google/gemma-3-1b-it | 1B | Gemma 3 | Gemma terms (gated download) | 3.0 / 1.6 GB |
| `qwen25_15b` | Qwen/Qwen2.5-1.5B-Instruct | 1.5B | Qwen2.5 | Apache-2.0 | 4.1 / 1.9 GB |
| `qwen3_17b` | Qwen/Qwen3-1.7B | 1.7B | Qwen3 | Apache-2.0 | 4.5 / 2.1 GB |
| `llama32_3b` | meta-llama/Llama-3.2-3B-Instruct | 3.2B | Llama 3.2 | Llama 3.2 Community License (gated download) | 7.8 / 3.2 GB |
| `phi4_mini` | microsoft/Phi-4-mini-instruct | 3.8B | Phi-4 (Phi-3 architecture) | MIT | 9.2 / 3.6 GB |
| `qwen3_4b` | Qwen/Qwen3-4B | 4B | Qwen3 | Apache-2.0 | 9.6 / 3.8 GB |
| `mistral_7b` | mistralai/Mistral-7B-Instruct-v0.3 | 7.2B | Mistral | Apache-2.0 | 16.6 / 6.2 GB |

The memory column is the approximate size of the weights for answering questions; training needs more (Section 2.1). The app shows these figures next to the model selectors. Qwen3 models run in non-thinking mode, so they answer directly without a hidden reasoning block. Llama and Gemma need a one-time licence acceptance (Section 3.8). Check each licence yourself before publishing results or models.

### 1.2 The four answer modes

| Mode | What happens | Needs |
|---|---|---|
| Raw | The published instruction model answers as downloaded. | Nothing extra |
| Fine-tuned | The model answers with a LoRA adapter trained on your data. | A completed training run for that model and dataset |
| RAG + raw | Similar solved questions from your training set are retrieved and placed in the prompt; the raw model answers. | A RAG index |
| RAG + fine-tuned | Retrieval plus your trained adapter. | A training run and a RAG index |

"Raw" means the instruction-tuned checkpoint without adaptation to your data, not an untrained base model.

### 1.3 How the pieces fit together

| Component | Location | Role |
|---|---|---|
| Data import and splitting | `bnqa/data.py` | Reads files, normalises Unicode, removes duplicates, creates grouped splits |
| Retrieval | `bnqa/retrieval.py` | BM25 or hybrid (BM25 + multilingual embeddings) search over training rows |
| Training | `bnqa/train.py` | LoRA/QLoRA fine-tuning with validation, progress and takeaways |
| Model engine | `bnqa/engine.py` | Loads models and adapters, builds prompts, generates answers |
| Workflows | `bnqa/workflow.py` | Single answers, comparisons, benchmarks and reports |
| Takeaways | `bnqa/insights.py` | Turns measurements into key takeaways |
| Local server | `bnqa/server.py` | Web API, job queue, persistent inference worker |
| Web app | `web/` | Browser interface |
| Desktop app | `desktop/` | Electron window around the same interface |
| Cloud notebook | `notebooks/train_on_cloud_gpu.ipynb` | Train and benchmark on Colab or Kaggle GPUs |

## 2. Before you start

### 2.1 Hardware

These are starting points, not measured guarantees. Memory use depends on sequence length, output length, batch size and retrieval context.

| Hardware | What is practical |
|---|---|
| Laptop or desktop without a suitable GPU | Demo mode, data import, BM25 retrieval, and slow CPU inference with Qwen3 0.6B. Use the cloud notebook or a GPU server for training. |
| GPU with about 4–8 GB memory | Inference with the models up to about 4B in 4-bit; 4-bit QLoRA training of the smaller models with short sequences. |
| GPU with 16 GB (for example a T4) | 4-bit QLoRA training of all eight models, one at a time. Mistral 7B needs 4-bit here. Gemma may need a BF16-capable GPU (see Troubleshooting). |
| GPU with 24–48 GB | Native-precision LoRA for the models up to 4B, QLoRA for all; longer sequences. |
| Several GPUs | The job queue runs one job per GPU in parallel, for example four models training at once on four GPUs. A single job can also use several GPUs (**GPUs per job**), which splits a large model's layers across them. `BNQA_GPUS=0,1` limits the app to chosen GPUs. |

As a rough rule, model weights alone take about 2 bytes per parameter at 16-bit precision and about 0.5–0.7 bytes per parameter in 4-bit. Training needs more memory than the weights: activations, adapter gradients and optimizer state come on top.

### 2.2 Software

- Miniforge, Miniconda or Anaconda (conda 23.10 or newer recommended). Conda provides Python 3.11.
- For NVIDIA GPUs: a recent NVIDIA driver compatible with CUDA 12.6 wheels. The setup script does not install drivers.
- For the desktop app: nothing extra. Node.js 22 comes with the conda environment.
- Internet access on first use to download models from Hugging Face, unless you provide local model folders (Section 15.2).
- A Hugging Face account for Gemma (Section 3.8).

### 2.3 Package contents

| Path | Contents |
|---|---|
| `bnqa/` | Python backend |
| `web/` | Web interface |
| `desktop/` | Desktop app source |
| `notebooks/` | Cloud GPU notebook |
| `data/` | 30-row illustrative sample and example configuration files |
| `conda/` | Conda environment files (CUDA, CPU, macOS, demo) |
| `scripts/` | Conda setup and launch scripts |
| `tests/` | Automated tests |
| `docs/` | Implementation guide, validation record, screenshots |
| `requirements.txt`, `requirements-cuda.txt` | The same pins for pip-only use (cloud notebook) |

## 3. Installation with conda

This edition installs everything into a **conda environment**. Conda supplies Python 3.11 and Node.js 22 (for the desktop app). Inside the environment, pip installs the exact pinned machine-learning stack: PyTorch 2.8.0, Transformers 4.56.2, PEFT 0.17.1, Accelerate 1.10.1 and the others. PyTorch's official wheels are used because PyTorch no longer publishes new releases to its own conda channel. Nothing is installed system-wide and no administrator rights are needed.

### 3.1 Unpack the package

1. Extract the zip file to a folder you own, for example `~/bangla_qa_lab` or `C:\Users\you\bangla_qa_lab`.
2. Open a terminal in that folder (on Windows, the **Miniforge Prompt**; see 3.2). All commands below are run from there.

### 3.2 Install conda

1. Download **Miniforge** from https://conda-forge.org/download/ and run the installer for your system. Miniforge uses the free conda-forge channel by default. Miniconda or Anaconda also work, because the environment files select conda-forge explicitly.
2. Linux and macOS: when asked, allow the installer to initialise your shell. Otherwise run `~/miniforge3/bin/conda init` afterwards.
3. Windows: use the **Miniforge Prompt** from the Start menu, or run `conda init powershell` once to use conda in any PowerShell window.
4. Open a new terminal and check:

```bash
conda --version
```

Conda 23.10 or newer is recommended, because it uses the fast libmamba solver by default.

### 3.3 Choose an environment file

| File | Use it for | PyTorch build |
|---|---|---|
| `conda/environment-cuda.yml` | Linux or Windows with an NVIDIA GPU | 2.8.0 for CUDA 12.6, plus bitsandbytes for 4-bit QLoRA |
| `conda/environment-cpu.yml` | Linux or Windows without a suitable GPU | 2.8.0 CPU build |
| `conda/environment-macos.yml` | macOS (Apple silicon or Intel) | 2.8.0 (runs on CPU in this app) |
| `conda/environment-demo.yml` | Demo mode and data preparation only | none |

The first three create an environment named `bnqa`; the demo file creates `bnqa-demo`. On GPU machines the CUDA runtime ships inside the PyTorch wheel. You need only an NVIDIA driver that supports CUDA 12.6: no system CUDA toolkit and no conda `cudatoolkit` package.

### 3.4 Create the environment on Linux

1. Run the setup script with `cuda` or `cpu`:

```bash
bash scripts/conda_setup.sh cuda
```

The script:

   - creates the `bnqa` environment from the matching file, or updates it with `--prune` if it already exists;
   - checks the installed packages with `pip check`;
   - runs the system check (`doctor`);
   - records `installed-environment-bnqa.txt` (exact pip versions) and `conda/environment-bnqa.lock.yml` (exact conda versions) for reproducibility.

2. Activate the environment. Do this in every new terminal before using the app:

```bash
conda activate bnqa
```

3. Confirm the system check result (Section 3.7).

The same environment can be created by hand with `conda env create -f conda/environment-cuda.yml`.

### 3.5 Create the environment on Windows

1. Open the **Miniforge Prompt** (or PowerShell after `conda init powershell`) in the project folder.
2. Run the setup script with `cuda` or `cpu`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\conda_setup.ps1 -Profile cuda
```

3. Activate the environment:

```powershell
conda activate bnqa
```

If your organisation blocks PowerShell scripts, run `conda env create -f conda\environment-cuda.yml` instead.

### 3.6 Create the environment on macOS

```bash
bash scripts/conda_setup.sh macos
conda activate bnqa
```

The app runs on CPU on macOS; Apple GPU (MPS) acceleration is not implemented. macOS has not been tested; treat it as best effort.

### 3.7 Verify the installation

1. With the environment active, run the system check:

```bash
python -m bnqa.cli doctor
```

2. Check the output:
   - `conda_env` shows `bnqa`, and `python_executable` points inside the environment;
   - every package under `packages` is `true` (`bitsandbytes` only matters for 4-bit on CUDA; `sentence_transformers` only for hybrid retrieval);
   - on a GPU machine, `cuda_available` is `true` and `gpus` lists your GPU and its memory;
   - `workspace` shows where datasets, adapters and reports will be saved.
3. Optionally run the automated tests:

```bash
python -m unittest discover -s tests -v
```

Five real-model tests are skipped unless you configure test models (Section 16.3). All others should pass.

### 3.8 Gemma and Llama access (optional)

Gemma and Llama are gated models. To use them:

1. Sign in at huggingface.co and open the pages for `google/gemma-3-1b-it` and `meta-llama/Llama-3.2-3B-Instruct`.
2. Accept each licence. Llama requests are reviewed by Meta; access is usually granted within minutes to hours.
3. On the machine running the backend, with the environment active, log in:

```bash
hf auth login
```

4. Paste an access token with read permission. Alternatively set `HF_TOKEN` in the environment.

`python -m bnqa.cli doctor` reports whether a token is set. Without access, every step with that model fails with an access error (HTTP 401 or 403) while the other models work normally.

### 3.9 Desktop app (optional)

Node.js is already in the `bnqa` environment.

1. Start the desktop app with the launch script. On first use it installs the desktop dependencies automatically:

```bash
bash scripts/start_desktop.sh
```

On Windows: `powershell -ExecutionPolicy Bypass -File scripts\start_desktop.ps1`.

2. Optional installation check. With the environment active, it starts the app, waits for the backend, saves a screenshot to your temporary folder and exits:

```bash
conda activate bnqa
cd desktop
npm install
npm run smoke
```

A line starting with `SMOKE_OK` means the desktop app works.

The desktop app finds the backend's Python by itself. If `BNQA_PYTHON` is not set, it looks for the conda environment named by `BNQA_CONDA_ENV` (default `bnqa`): first the active environment, then the `envs` folder of common conda installations (Miniforge, Miniconda, Anaconda, Mambaforge, `~/.conda`, `/opt/conda`, and on Windows `%LOCALAPPDATA%` and `C:\ProgramData`). An installed desktop app started from an icon therefore works without extra settings.

### 3.10 Managing the environment

| Task | Command |
|---|---|
| Activate | `conda activate bnqa` |
| Update after an environment file changes | `conda env update -n bnqa -f conda/environment-cuda.yml --prune` (or rerun the setup script) |
| Use another name | `bash scripts/conda_setup.sh cuda myname`, then set `BNQA_CONDA_ENV=myname` for the launch scripts and desktop app |
| Save settings in the environment | `conda env config vars set -n bnqa HF_HOME=/big/disk/hf BNQA_HOME=/big/disk/qa`, then re-activate |
| Reproduce on another machine | Use the same environment file; compare against the saved `.lock.yml` and `installed-environment-bnqa.txt` |
| Remove | `conda env remove -n bnqa` (your workspace and model cache are kept) |

## 4. Preparing your dataset

### 4.1 Supported formats

XLSX, JSON (an array of rows, or an object with a `data` or `rows` array), JSONL (one JSON object per line), CSV, TSV and delimited `.txt`. CSV files may use commas, semicolons (common in European Excel exports), tabs or pipes; the separator is detected from the header line. Text files may be UTF-8 (with or without byte-order mark) or UTF-16, as saved by Excel's "Unicode text".

Chat and instruction datasets are understood directly:

- OpenAI chat format: `{"messages": [{"role": "user", …}, {"role": "assistant", …}]}`; every user→assistant pair becomes one row;
- ShareGPT: `{"conversations": [{"from": "human", …}, {"from": "gpt", …}]}`;
- Alpaca: `instruction`, optional `input`, `output`; instruction and input together form the question;
- nested objects are flattened (`meta.source` is matched like `source`), and SQuAD-style answers (`{"text": [...]}`) are unpacked.

Images, PDFs and screenshots are not datasets: the application reads text only.

### 4.2 Columns

Your columns can have **any names**. At import the app aligns them to the fields of `data/sample.json`:

| Field | Required | Purpose | Recognised automatically from |
|---|---|---|---|
| `Question_OCR` | Yes | Question text | headers such as question, prompt, problem, query, instruction, প্রশ্ন, সমস্যা; otherwise the column that reads most like questions (question marks, কত, নির্ণয়, find, solve …) |
| `Answer_OCR` | Yes | Reference answer or worked solution | answer, solution, response, output, explanation, উত্তর, সমাধান, ব্যাখ্যা; otherwise the longest remaining text column |
| `final_answer` | Optional | Short final result, e.g. `2`, `x = 3`, `12 টাকা`. Enables mathematical scoring and teaches `<final>…</final>` | final_answer, final, result, answer_key, correct_answer, চূড়ান্ত_উত্তর, ফলাফল; or a column of short values that appear inside the solutions |
| `source_id` | Strongly recommended | Exam, book chapter or document of each row; keeps related rows in one split | source, exam, board, paper, chapter, book, উৎস, বোর্ড, অধ্যায়, পরীক্ষা |
| `id` | Optional | Unique row ID; generated if missing | id, qid, serial, ক্রমিক |
| `relevant_ids` | Optional | Training-row IDs that should be retrieved (list or comma-separated); enables retrieval scoring | relevant_ids, related_ids, references |
| `Question_Image`, `Answer_Image` | Optional | Metadata only; images are never read | image, figure, ছবি, or a column of image file names |

When a file has both a short "answer" column and a long solution column, the long one becomes `Answer_OCR` and the short one `final_answer`. Every choice is shown with a reason and a confidence before import, and you can change any of them (Section 6.).

**No final-answer column?** The app reads the final value from the end of each solution, but only from unambiguous forms: a labelled line (`উত্তর: 12 টাকা`, `Answer: 5`, `অতএব x = 3`) or a single-variable assignment (`x = 3`). An intermediate line such as `2x = 6` is never used. The audit says how many final answers came from the file and how many were read from solutions.

### 4.3 Example rows

| id | Question_OCR | Answer_OCR | source_id | final_answer |
|---|---|---|---|---|
| q001 | যদি 2x + 3 = 7 হয়, x এর মান নির্ণয় কর। | উভয় পাশ থেকে 3 বিয়োগ করলে, 2x = 4। উভয় পাশকে 2 দিয়ে ভাগ করলে x = 2। | ssc_2023_dhaka | 2 |
| q002 | Solve কর: 2x + 4 = 10. x কত? | প্রথমে 4 subtract করি: 2x = 6. Then divide by 2, তাই x = 3। | ssc_2023_dhaka | 3 |
| q003 | If 2x + 5 = 13, find x. | Subtract 5 from both sides: 2x = 8. Divide by 2: x = 4. | hsc_2022_ctg | 4 |

### 4.4 Minimum size and splitting rules

- At least **10 unique rows** and **3 independent source groups** are required.
- Rows are grouped by `source_id`. Rows with identical questions (after case and whitespace normalisation) are joined into the same group even if their sources differ.
- Groups are shuffled with a fixed seed and split about **80 / 10 / 10** by group count into train, validation and test sets.
- If `source_id` is missing, the importer tries to derive it from image file names such as `SSC_BAR_GM_2023_Q01.png` (giving `SSC_BAR_GM_2023`). If that fails, each distinct question becomes its own group and a warning is shown.
- Exact duplicate question–answer pairs are removed. Rows missing a question or answer are rejected and listed.

Keeping exams together matters: if questions from one exam appear in both training and test sets, benchmark scores become optimistic.

### 4.5 Checklist before importing

1. Check OCR for mathematical symbols: minus signs, exponents, roots, fractions, set notation and Bangla digits.
2. Add a text description where a solution depends on a diagram the OCR did not capture.
3. Fill `source_id` for every row.
4. Add `final_answer` if you want exact final-answer scoring. It is the most meaningful automatic metric for mathematics.
5. Save as UTF-8 (for CSV) or XLSX.

## 5. Starting the application

### 5.1 Web app

```bash
conda activate bnqa
python -m bnqa.cli serve
```

Or, without activating: `bash scripts/start_web.sh` (Windows: `powershell -File scripts\start_web.ps1`).

Open **http://127.0.0.1:8765** in your browser. To use another port, add `--port 8766`. Stop the server with Ctrl+C.

### 5.2 Demo mode

To explore the interface without installing machine-learning libraries, use the small demo environment:

```bash
conda env create -f conda/environment-demo.yml
conda activate bnqa-demo
python -m bnqa.cli serve --demo
```

Demo mode supports import, indexing and retrieval. "Answers" are clearly labelled retrieved excerpts, and training and benchmarking are disabled.

### 5.3 Desktop app

From the project folder:

```bash
bash scripts/start_desktop.sh
```

On Windows: `powershell -ExecutionPolicy Bypass -File scripts\start_desktop.ps1`. With the environment active you can also run `npm start` in the `desktop` folder.

The desktop app starts its own backend on a free port and closes it when you quit. It stores its workspace in the operating system's application-data folder unless you set `BNQA_HOME` (Section 15.1). While a job runs, closing the window asks you to wait.

### 5.4 Using a remote GPU server from your laptop

1. On the server, start the backend (it listens only on the server's loopback address):

```bash
conda activate bnqa
CUDA_VISIBLE_DEVICES=0 python -m bnqa.cli serve --port 8765
```

2. On your laptop, open an SSH tunnel:

```bash
ssh -N -L 8765:127.0.0.1:8765 user@server
```

3. Open http://127.0.0.1:8765 in the laptop browser, or start the desktop app with `BNQA_URL=http://127.0.0.1:8765 npm start`.

Files you upload are stored on the server, where the backend runs. Never expose the server port directly to a network; use SSH.

### 5.5 Screen layout

- **Header**: backend status, including whether a model is loaded in memory and whether local model folders are configured.
- **Context bar**: the active **Dataset**, **RAG index**, **Device** (Auto, CPU or CUDA GPU) and **Weights** (native precision or 4-bit). These apply to every tab.
- **Four tabs** in workflow order: **1 Data**, **2 Train**, **3 Ask**, **4 Benchmark**.
- **Jobs panel** at the bottom: status, progress bar, **Cancel** button and live log of the current or a recent job.

Only one job runs at a time. Starting another shows a message until the first finishes or is cancelled.

## 6. Step 1 — Import your data (Data tab)

1. Open the **Data** tab.
2. Click **File** and choose your dataset (up to 28 MB in the browser; use the command line for larger files, Section 13.).
3. Optional settings:
   - **Sheet**: for XLSX files with several sheets; otherwise the first sheet is used.
   - **Split seed** (default 42): decides which source groups go to train, validation and test. Import the same file with other seeds to measure how much results depend on the split (Section 12.).
   - **LaTeX in the data**: *Keep as is*, or *Convert to plain Unicode maths*, which turns `$\frac{1}{2}$` into `1/2`, `x^{2}` into `x²` and `\sqrt{x}` into `√x` in questions and answers. Converting teaches fine-tuned models to answer without LaTeX.
4. Click **Detect columns**. A table shows, for each field, the column chosen, the reason and a confidence; uncertain choices are marked "(check)". A preview shows the first question and its answer as they will be used.
5. Change any field with its drop-down, or set it to "— none —". Question and answer are required.
6. Click **Import and split**.
7. Read the **Dataset audit**:
   - **Train / Validation / Test**, **Source groups**, **Duplicates removed**, **Rows rejected** (with reasons for the first ones);
   - **Scripts**: how many rows are Bangla-script, mixed, or Latin-script;
   - **Columns**: the mapping that was used, and the split seed;
   - **Final answers**: how many came from the file, how many were read from solutions, how many are missing;
   - warnings, for example about missing source IDs, uncertain detection, or repeated questions with different answers.
8. Click **Download aligned file** to get the accepted rows in the `sample.json` field layout (`aligned.json`). Check a few rows, especially derived final answers.

To try the application without your own data, click **Use the 30-row sample**. The sample is illustrative only.

Importing identical content with the same seed produces the same dataset ID, so re-importing does not create duplicates. Datasets imported with different seeds get different IDs; switch between them in the context bar.

**Bangla script classification.** Rows are labelled `bangla_script`, `mixed_script` or `latin_or_other` from the characters they contain. A Bangla question with a variable such as `x` counts as mixed. This is a character heuristic, not language detection.

## 7. Step 2 — Build the retrieval index (Data tab)

RAG modes need an index of your training rows.

1. In **Build the retrieval index**, choose a **Retriever**:
   - **BM25 keyword search**: fast, fully offline, works well when similar problems share numbers and wording;
   - **Hybrid**: BM25 combined with `intfloat/multilingual-e5-small` embeddings through reciprocal-rank fusion. It downloads the embedding model on first use and can match paraphrases across Bangla and English.
2. Click **Build index**. Progress appears in the Jobs panel.
3. When it finishes, the index appears in the **RAG index** selector of the context bar, and RAG cells become available in the Ask and Benchmark grids.

Only the **training split** is indexed, so validation and test answers can never be retrieved. Each training row becomes one or more passages of the form "Question: … Solution: …".

## 8. Step 3 — Fine-tune models (Train tab)

### 8.1 Train one model

1. Open the **Train** tab.
2. In the context bar, set **Device** to **CUDA GPU** (or **Auto**) and **Weights** to **Native precision** for LoRA, or **4-bit** for QLoRA on smaller GPUs.
3. Choose the **Model**. Start with Qwen3-0.6B to confirm your setup works.
4. Set the training options (Section 8.2), or keep the defaults.
5. Click **Train this model**.
6. Watch progress:
   - the progress bar shows step, total steps and estimated time left;
   - the **Jobs** log shows loading, tokenisation and each optimizer step;
   - the loss chart updates with training loss (blue line) and validation loss (orange points).
7. When training finishes, the results panel shows the run's facts and **Key takeaways**, and the run appears in **All training runs**.
8. To stop early, click **Cancel** in the Jobs panel. The run is marked *cancelled* and is never offered as an adapter.

### 8.2 Training options

| Option | Default | Range | Guidance |
|---|---|---|---|
| Epochs | 3 | 1–100 | Passes over the training set. More epochs can overfit small datasets. |
| Sequence length | 1024 | 128–8192 | Maximum tokens per example (prompt plus answer). Longer rows are **skipped**, never cut off. |
| LoRA rank | 8 | 1–128 | Adapter capacity. 8–16 is typical; higher uses more memory. |
| Batch size | 1 | 1–32 | Examples per step per device. Keep 1 on small GPUs. |
| Gradient accumulation | 8 | 1–128 | Steps accumulated before an update. Effective batch = batch size × accumulation. |
| Learning rate | 0.0002 | 1e-7–0.01 | 1e-4 to 3e-4 is a common LoRA range. |
| Checkpoint every N steps | 0 (each epoch) | 0 or more | Evaluates and saves a resumable checkpoint every N optimizer steps. Smaller N loses less work after an interruption but adds evaluations. |
| GPUs per job | 1 | 1–16 | More than one splits the model's layers across GPUs, for models that do not fit on one. |
| LoRA targets | Attention layers | Attention / All linear | **All linear** also adapts the feed-forward layers: stronger adaptation, about 2–3× more trainable parameters. Layer names are chosen per architecture; Phi-4-mini uses its fused `qkv_proj` and `gate_up_proj` layers. |

Fixed settings: LoRA alpha is twice the rank, dropout 0.05, weight decay 0.01, warmup 5%, gradient checkpointing on, seed 42. On CUDA the app uses BF16 when the GPU supports it, otherwise FP16. On CPU it uses FP32.

### 8.3 What happens during training

1. The base model loads (4-bit NF4 with double quantisation if you chose 4-bit).
2. Each training and validation row is formatted with the model's own chat template. The model learns only the answer tokens; the prompt is masked from the loss.
3. If a row has `final_answer`, the target answer ends with `<final>…</final>`.
4. Rows longer than the sequence length are excluded and listed by ID.
5. The app measures tokenizer cost on your rows: characters per token for each script, and the median, 95th percentile and maximum row length in tokens.
6. Validation loss is measured before training, after each epoch (or every N steps) and at the end.
7. The adapter from the checkpoint with the lowest validation loss is saved. Intermediate checkpoints are kept while training runs, so an interrupted run can resume, and deleted once it completes.
8. The prompt version is recorded with the adapter. Version 1.2 uses a new prompt (reply language and plain maths, Section 9.3); adapters trained with 1.1 keep using the prompt they were trained with.

### 8.4 Train all models

Click **Train all models**. One training job per model is added to the queue with the current settings. With one GPU (or on CPU) they run one after another; with several GPUs they run in parallel, one per GPU. Each job runs in its own process, so memory is released between models. When all are done, the notice summarises how many succeeded and each model's validation loss change. A failure in one model (for example Llama without licence access) does not stop the others.

Validation loss values are **not comparable across model families**, because the models use different tokenizers. Compare models only on the held-out benchmark.

### 8.5 Reading the training results

The **Training results** panel shows the run selected at the top of the panel:

- **Loss chart**: training loss per step and validation loss per evaluation. A falling orange line means the model is getting better at predicting held-out answers.
- **Facts**: model, status, validation loss before and after, epochs, learning rate, LoRA settings, rows used and skipped, 95th-percentile tokens per row, trainable parameters, minutes, and peak GPU memory.
- **Key takeaways**, computed from the run:

| Takeaway | Meaning | What to do |
|---|---|---|
| Validation loss fell X% | The adapter learned the style of your answers. | Continue to the benchmark. |
| Validation loss rose | Fine-tuning made held-out answers less likely. | Lower the learning rate or epochs. |
| Validation loss barely changed | Little learning happened. | Raise epochs or learning rate, the rank, or use all-linear targets. |
| Overfitting signal | Validation loss was lowest at an earlier epoch, then rose. | The best epoch is already saved; use fewer epochs next time. |
| Generalisation gap | Training loss is far below validation loss. | More data or diverse sources will help more than more epochs. |
| Rows excluded for length | Some rows exceeded the sequence length. | Raise the sequence length if memory allows. |
| Tokenizer cost | How many more tokens Bangla or mixed text needs than English. | Budget sequence length, context and output tokens accordingly. |
| Only N training rows | Small training set. | Expect modest, variable gains; rely on the benchmark. |

The **All training runs** table lists every run for the active dataset with loss before and after, change, rows used and skipped, and duration. Click **View** to open any run.

Loss measures how likely the reference answers are; it does not prove mathematical correctness. Always confirm with the benchmark.

### 8.6 Cancelling and resuming


**Cancel** (in the Jobs panel, or next to each queued or running job) asks the worker to stop. It stops at the next safe point, records the run as `cancelled` and keeps its checkpoints. This works the same way on Windows, Linux and macOS. If a worker does not respond within a minute, for example because it is stuck in one very long GPU operation, it is stopped forcibly and the run is marked `interrupted`; the Jobs panel then says "(worker had to be stopped)".

A run that was cancelled, interrupted by a crash or power cut, or failed after saving at least one complete checkpoint shows a **Resume** button in the runs table and under the loss chart. Resuming continues from the newest complete checkpoint with the original settings: the optimizer state, learning-rate schedule and step counter continue where they stopped, steps logged after that checkpoint are replayed, and the total training time adds up across attempts. The run's facts show which step it resumed from.

## 9. Step 4 — Ask questions (Ask tab)

### 9.1 Ask one model

1. Open the **Ask** tab.
2. Choose the **Model** and **Mode**.
3. For fine-tuned modes, choose the **Adapter**. The newest adapter for this model and dataset is selected by default, labelled with its date and validation loss.
4. For RAG modes, make sure a **RAG index** is selected in the context bar.
5. Type the question in Bangla, English or both.
6. Optionally open **Generation settings** (Section 9.2).
7. Click **Get answer**.

The first question with a model loads it, which can take from seconds to minutes. The model then stays in memory, so later questions with the same model, in any of its four modes, start immediately. Click **Free model memory** to unload it. Training and benchmark jobs also unload it automatically.

### 9.2 Generation settings

| Setting | Default | Guidance |
|---|---|---|
| Output tokens | 256 | Maximum answer length. Worked solutions often need 512–1024. Remember that Bangla uses more tokens per word. |
| Context tokens | 2048 | Maximum prompt plus output. If retrieved passages do not fit, the least relevant ones are dropped. |
| Passages to retrieve | 3 | Number of retrieved passages for RAG modes (1–10). |
| Temperature | 0 | 0 gives repeatable (greedy) answers. Higher values sample with top-p 0.9. |

### 9.3 Reading the answer

While the model writes, the answer appears **word by word** (streaming); in comparisons, every card fills in as its combination answers.

- **Answer**: shown like a chat message. Paragraphs, lists and **bold** text are formatted; formulas written in LaTeX (`$…$`, `$$…$$`, `\(…\)`, `\[…\]`) are typeset, so no dollar signs or backslashes appear; plain powers such as `x^2` are shown as superscripts; the value inside `<final>…</final>` appears as a highlighted **Final answer** chip. Prices such as "$5" stay as written.
- **Language**: the prompt tells the model to reply in Bangla when the question is mostly Bangla, in English when it is mostly English, and in the same mix otherwise, and to write maths as plain Unicode (×, ÷, −, ², √) rather than LaTeX.
- **Facts**: model, mode, generation seconds, tokens per second, prompt tokens, output tokens, model load time (or "reused"), and GPU memory.
- **Key takeaways** for this answer:
  - whether the answer kept the question's main script, or drifted;
  - the extracted `<final>` answer, or the labelled last line used instead;
  - how many arithmetic steps could be checked and whether they hold, with the first failing step;
  - whether the final answer satisfies the question's equation when substituted;
  - for RAG: which retrieved passages were cited ([S1], [S2] …), whether none were cited, and whether the answer copies long phrases from a retrieved solution;
  - dropped passages, truncation at the output limit, and model-load reuse.
- **Retrieved passages used**: the exact passages placed in the prompt, with their source groups.

Click **Save as JSON** to keep the full result, including sources and measurements.

### 9.4 Compare one question across models and modes

The lower part of the Ask tab answers the question in the box above with several combinations at once.

1. In the grid, rows are models and columns are modes. Click cells to select them.
   - Click a **model name** to toggle its whole row, or a **mode heading** to toggle its column.
   - Greyed cells explain what is missing: "Train this model first" for fine-tuned modes without an adapter, or "Build a RAG index first".
2. Click **Answer with selected**.
3. Each model loads once and answers in all of its selected modes; each card fills in live as it answers.
4. Read the answer cards side by side. Each card shows timing, output tokens, passages used and its own takeaways.
5. The **Key takeaways** above the cards summarise:
   - how many answers agree on the same `<final>` value (agreement is not proof);
   - the fastest combination;
   - combinations with language drift or truncated output;
   - skipped or failed combinations and why.

One question is only an anecdote. Use the benchmark for conclusions.

## 10. Step 5 — Benchmark on held-out questions (Benchmark tab)

### 10.1 Run a benchmark

1. Open the **Benchmark** tab.
2. Select cells in the grid, as in Section 9.4. For the full experiment, select all 32 cells after training all eight models and building an index.
3. Set **Questions to use**: 0 uses the whole test split. Start with a small number, such as 10–20, to check settings and runtime.
4. Set **Samples per question**. 1 (default) gives one greedy answer per question. With 3–10, each question is answered several times with sampling (temperature 0.7 unless the Ask tab sets a higher one); the report then gives the mean score, a majority-vote answer and pass@k (Section 10.3). Runtime grows with the number of samples.
5. **GPUs per job**: more than one splits large models across GPUs.
6. Output tokens, context tokens and passages come from the Ask tab's generation settings. Set output tokens high enough for complete solutions; truncated answers score poorly.
7. Click **Run benchmark**. If other jobs occupy the GPUs, it waits in the queue.
8. Follow the progress bar ("answers done of total, current combination") and the Jobs log.

The newest adapter per model is used. Each model is loaded once for all of its modes. Answers are saved question by question, so an interrupted benchmark can resume (Section 10.5 onwards).

### 10.2 Read the results

- **Report selector** (top right): pick any saved benchmark for the active dataset. Each entry shows its status, completed combinations, number of questions and samples.
- **Heatmap**: models × modes, coloured from worst (red) to best (green), with the **95% confidence interval** and number of questions under each value. The best cell is outlined. When all values are equal, cells are neutral grey, because there is no winner. Use **Colour by** to switch metrics; the default is *Final answer correct (maths)*.
- **Key takeaways**: see Section 10.4.
- **Paired comparisons**: for each model, the effect of fine-tuning, of RAG, of RAG on top of fine-tuning, and of both: mean difference, 95% interval, better/worse/tied question counts, and sign-test p-value. An interval that excludes zero (shown in bold) means the change is larger than the question-to-question noise.
- **All metrics**: the full table for every combination, including skipped and failed ones with reasons.
- **Question-by-question**: pick a combination and read each question, the model's answer and the reference, rendered with formulas. The header line shows whether the final answer was correct and how it was matched (exact, numeric, unit, set, symbolic), how many steps were checked, whether the question's equation is satisfied, and for several samples the voted answer and agreement. Always read some of these before trusting a ranking.

### 10.3 Metrics

| Metric | Definition |
|---|---|
| Final answer correct (maths) | Main metric when `final_answer` exists. The model's final answer (from `<final>`, or a clearly labelled last line) is compared **by value**: `1/2` = `0.5` = `০.৫`; `0.33` = `1/3` (rounded to the reference's decimals); `50%` = `0.5`; `100 cm` = `1 m`, `1 কিমি` = `1000 মিটার`, `৳20` = `20 টাকা`; sets and `±` in any order (`x = 2, 3` = `3 or 2`); expressions and equations by random-point testing (`2(x+1)` = `2x+2`, `y = 2x+1` = `2x − y + 1 = 0`). Different units of different kinds (`5 kg` vs `5 cm`) are wrong. |
| Final answer, exact text | Legacy 1.1 metric: `<final>` text equal to `final_answer` after normalisation. Kept for comparison with older reports. |
| Units ok | For references with a unit: share of final answers that give a compatible unit (a correct number without its unit counts as correct above but not here). |
| Arithmetic steps correct | Every `a = b` step in the answer where both sides can be evaluated (pure arithmetic, or one variable with the final value substituted) is checked; share that hold. Also reports the first failing step. |
| Satisfies question | The final answer substituted into the question's one-variable equation(s); share of answers that satisfy them. Only counted when the question contains such an equation. |
| Final tag rate | Share of answers that used `<final>…</final>`. |
| Majority vote correct | With several samples: the most common final answer (answers grouped by mathematical equivalence) is correct. |
| Pass@k | With several samples: at least one sampled answer is correct. |
| Sample agreement | With several samples: share of samples that agree with the majority answer. |
| Token F1 / Character F1 | Word- and character-level overlap with the reference, after LaTeX is converted to plain text. |
| Exact match | Whole answer identical to the reference after normalisation. Rare for worked solutions. |
| Script kept | Share of answers that keep the question's main script. |
| Truncated | Share of answers that hit the output-token limit. |
| Seconds per answer, tokens per second, peak GPU GiB | Speed and memory measurements. Tokens per second is not comparable across tokenizers. |
| Retrieval recall / MRR | Needs `relevant_ids`: share of relevant rows retrieved, and reciprocal rank of the first relevant one. |

Every quality metric gets a **95% bootstrap confidence interval** over questions (2,000 resamples, fixed seed, so reports are reproducible). Results are also broken down by script category (Bangla, mixed, Latin), each with its own intervals.

**What is checked and what is not.** Numbers, fractions, decimals, percentages, units, sets and simple algebra are verified; so are arithmetic steps and consistency with the question's equation. Proofs, explanations in words, geometry and anything needing a diagram are not verified; read those answers yourself.

### 10.4 Benchmark takeaways

Takeaways use mathematically checked final-answer accuracy when every combination has `final_answer` references, otherwise token F1. They report:

- the best combination and its margin over the runner-up, or a tie, or "no winner" when all scores are zero;
- a warning when there are fewer than 30 test questions, where differences under about 0.05 are likely noise;
- the best mode for each model;
- the effect of **fine-tuning**, **RAG**, **RAG on top of fine-tuning** and **RAG + fine-tuning versus raw**: the mean change across models, question-level counts of better, worse and tied answers, and which models show a change whose 95% interval excludes zero (or that no change is larger than the noise);
- the best combination for each script category;
- a faster alternative within 0.02 of the best score, if one exists;
- combinations with language fidelity below 80%, or more than 20% truncated answers;
- retrieval recall, if labelled;
- skipped or failed combinations with reasons;
- a closing note on what the scores verify and on repeating the benchmark with other split seeds.

### 10.5 Export

| Button | File | Contents |
|---|---|---|
| HTML report | `report_….html` | Standalone report: takeaways, heatmap table with 95% intervals, paired comparisons, all metrics, script breakdown, sample predictions with typeset formulas (works offline) |
| CSV | `report_….csv` | One row per combination with all aggregate metrics |
| Takeaways | `report_….md` | Key takeaways as Markdown |
| Full JSON | `report_….json` | Everything, including every prediction, reference, source passage and configuration |

### 10.6 Resuming and combining reports


**Resume.** A benchmark that was cancelled or interrupted shows **Resume** next to the report selector. Resuming keeps every finished combination and every question already answered, and continues with the rest using the original settings.

**Combine reports.** To see how much a ranking depends on the particular test questions, import the same file two or more times with different **split seeds**, train and benchmark each, then select the reports in **Combine reports** and click **Combine selected**. The table gives, for each combination, the mean and standard deviation of the main metric across reports, and the takeaways name the combinations within one standard deviation of the best and those that vary strongly between splits. Repeated runs with several samples can be combined the same way.

## 11. Training on a cloud GPU (Colab or Kaggle)

Use this if your computer has no suitable GPU.

1. Open `notebooks/train_on_cloud_gpu.ipynb` in Google Colab (**File → Upload notebook**) or Kaggle.
2. Select a GPU runtime (**Runtime → Change runtime type → GPU** in Colab).
3. Run the first cell to confirm the GPU name and memory.
4. Run **Unpack the package**. Upload the application zip when asked. Colab and Kaggle do not provide conda, so the notebook installs the same pinned packages with pip into the notebook's Python; the cloud's existing PyTorch is used. Results are fully compatible with your local conda installation.
5. In **Settings**, adjust `MODELS` (all eight by default), optional column-name overrides (leave `None` for automatic detection), `SAMPLES`, the training settings (4-bit QLoRA by default), the generation settings and `TEST_LIMIT`.
6. If you use Gemma or Llama, run the **Hugging Face login** cell and paste your token.
7. Run **Import your dataset**. Upload your file; the split summary and warnings are printed, and a BM25 index is built.
8. Run **Train all selected models**. Each model's takeaways are printed afterwards.
9. Run **Benchmark**. The takeaways print and the HTML report displays inside the notebook.
10. Optionally run **Try one question** to compare answers.
11. Run **Download the workspace** to save `bnqa_workspace.zip`.
12. On your computer, unzip it and start the app with that folder as the workspace:

```bash
conda activate bnqa
BNQA_HOME=/path/to/bnqa_workspace python -m bnqa.cli serve
```

Your datasets, training runs, adapters and reports now appear in the local web or desktop app. To use the adapters for new answers locally, the base models download on first use, or you can point to local copies (Section 15.2).

Cloud sessions are temporary: download the workspace before the session ends.

## 12. Recommended experiment protocol

For a fair comparison of all 32 combinations:

1. **Prepare data**: clean OCR, fill a source column for every row, include final answers (or clear last lines such as `উত্তর: 5`).
2. **Import** with **Detect columns**, check the mapping and the aligned file, and keep the dataset ID. All runs and reports are tied to it.
3. **Pilot**: train Qwen3-0.6B for one epoch, ask a few questions in all four modes, and run a benchmark limited to 10 questions.
4. **Choose settings on validation data only**: epochs, learning rate, rank and sequence length. Do not tune them by looking at test results.
5. **Check sequence coverage**: make sure few rows are skipped for any model. Tokenizers differ, so the same limit can skip different rows for different models.
6. **Train all eight** with the same settings (4-bit on GPUs under 16 GB). Read every run's takeaways.
7. **Set output tokens** high enough that under 20% of answers are truncated.
8. **Run the full benchmark** with all 32 cells. Consider 5 samples per question for the final run.
9. **Read the paired comparisons**: treat a difference as real only when its 95% interval excludes zero.
10. **Read predictions**, especially wrong final answers, failing steps, RAG answers that copy retrieved solutions, and language drift.
11. **Repeat on other splits**: import the file with 2–4 other split seeds, train and benchmark each, and use **Combine reports**. Report the mean and spread, not a single run.
12. **Keep** the dataset manifests, run manifests, report JSON and the environment record for reproducibility.

A human review sheet can record, for each prediction: final answer correct, steps correct, OCR problem present, diagram missing, evidence relevant, citation supported, and language appropriate.

## 13. Command-line reference

Every web action has a command-line equivalent. Run commands from the project folder with the `bnqa` environment active (`conda activate bnqa`). Commands print their JSON result to standard output and progress to standard error, so results can be piped to other tools.

| Command | Purpose |
|---|---|
| `python -m bnqa.cli serve [--port N] [--demo]` | Start the web server |
| `python -m bnqa.cli inspect FILE [--sheet NAME]` | Show the detected column mapping without importing |
| `python -m bnqa.cli prepare FILE [--question COL] [--answer COL] [--group COL] [--final COL] [--sheet NAME] [--seed N] [--latex keep\|plain]` | Import and split a dataset; columns are detected automatically, flags override |
| `python -m bnqa.cli index --config FILE` | Build a RAG index |
| `python -m bnqa.cli train --config FILE` | Train one model |
| `python -m bnqa.cli train_all --config FILE` | Train several models, one after another |
| `python -m bnqa.cli resume_train --config FILE` | Resume a run: `{"run": "run_…"}` |
| `python -m bnqa.cli chat --config FILE` | Answer one question |
| `python -m bnqa.cli compare --config FILE` | Answer one question with several combinations |
| `python -m bnqa.cli benchmark --config FILE` | Run a benchmark |
| `python -m bnqa.cli resume_benchmark --config FILE` | Resume a benchmark: `{"report": "report_…"}` |
| `python -m bnqa.cli combine --config FILE` | Combine reports: `{"reports": ["report_a", "report_b"]}` |
| `python -m bnqa.cli doctor` | Check the installation |

Example configuration files are in `data/`. Replace the placeholder dataset and index IDs with the IDs printed by `prepare` and `index`.

### 13.1 Configuration fields

| Field | Used by | Values |
|---|---|---|
| `dataset` | all | Dataset ID from `prepare` |
| `index` | chat, compare, benchmark | Index ID from `index`; needed for RAG modes |
| `method` | index | `bm25` or `hybrid` |
| `model` | train, chat | A model key (Section 1.1) |
| `models` | train_all, compare, benchmark | List of model keys; default all eight |
| `mode` | chat | `raw`, `finetuned`, `rag_raw`, `rag_finetuned` |
| `modes` | compare, benchmark | List of modes; default all four |
| `combos` | compare, benchmark | Explicit pairs, e.g. `[["qwen3_06b","raw"],["qwen3_4b","rag_finetuned"]]`; overrides models × modes |
| `adapter` | chat | Run ID for fine-tuned modes |
| `adapters` | compare, benchmark | Map of model key to run ID; default is the newest completed run |
| `question` | chat, compare | Question text |
| `device` | all model steps | `auto`, `cpu`, `cuda` |
| `quantization` | all model steps | `none` or `4bit` (CUDA only) |
| `epochs`, `max_length`, `rank`, `batch_size`, `accumulation`, `learning_rate`, `lora_targets` | train, train_all | See Section 8.2; `lora_targets` is `attention` or `all_linear` |
| `keep_checkpoints` | train, train_all | `true` keeps intermediate checkpoints |
| `checkpoint_steps` | train, train_all | Save a resumable checkpoint every N steps; 0 = each epoch |
| `gpus` | train, benchmark | GPUs per job (1–16); the web server assigns them |
| `samples` | benchmark | Answers per question (1–20); above 1 uses sampling and adds majority vote and pass@k |
| `run` | resume_train | Run ID to resume |
| `report` / `reports` | resume_benchmark / combine | Report ID to resume / list of report IDs to combine |
| `max_new_tokens`, `context_limit`, `top_k`, `temperature` | chat, compare, benchmark | See Section 9.2 |
| `limit` | benchmark | Number of test questions; 0 = all |
| `seed` | all | Random seed (default 42) |

### 13.2 Example: benchmark two models in two modes

```json
{
  "dataset": "ds_0123456789abcdef",
  "index": "idx_0123456789abcdef_bm25",
  "models": ["qwen3_06b", "qwen3_4b"],
  "modes": ["raw", "rag_finetuned"],
  "device": "cuda",
  "quantization": "none",
  "max_new_tokens": 512,
  "context_limit": 4096,
  "top_k": 3,
  "limit": 0
}
```

```bash
python -m bnqa.cli benchmark --config bench.json > result.json
```

Command-line jobs run directly, without the web server's one-job-at-a-time lock. Do not run them at the same time as a training job in the web app on the same GPU.

## 14. Where results are stored

Everything is saved in the workspace folder: `workspace/` inside the project for the web app, the application-data folder for the desktop app, or the folder named by `BNQA_HOME`.

| Folder | Contents |
|---|---|
| `datasets/<id>/` | `train.json`, `validation.json`, `test.json`, `manifest.json` (counts, groups, scripts, warnings, rejected rows) |
| `indexes/<id>/` | Passages, index manifest, and embedding vectors for hybrid indexes |
| `runs/<id>/` | `manifest.json` (settings, versions, losses, tokenizer profile, takeaways), `metrics.jsonl` (loss log), `progress.json`, `adapter/` |
| `jobs/<id>/` | Request, status, output log and result of each job |
| `reports/<id>/` | `manifest.json` (all predictions), `summary.csv`, `report.html`, `takeaways.md` |
| `uploads/<id>/` | Original uploaded files |
| `model_paths.json` | Optional local model folders (Section 15.2) |
| `chat_worker.log` | Log of the persistent inference worker |

Prediction files and logs contain your question text; handle them as private data. To start fresh, stop the app and delete the workspace folder.

## 15. Configuration

### 15.1 Environment variables

To store variables permanently in the conda environment, use `conda env config vars set -n bnqa NAME=value` and re-activate.


| Variable | Effect |
|---|---|
| `BNQA_HOME` | Workspace folder. Set the same absolute path for web and desktop to share datasets, adapters and reports. Run only one backend per workspace. |
| `BNQA_MODEL_PATHS` | Local model folders: a path to a JSON file or inline JSON (Section 15.2). |
| `BNQA_PYTHON` | Python interpreter the desktop app uses to start the backend. Overrides conda discovery. |
| `BNQA_CONDA_ENV` | Name of the conda environment used by the launch scripts and the desktop app (default `bnqa`). |
| `BNQA_DEMO=1` | Start the desktop app in demo mode. |
| `BNQA_URL` | Make the desktop app connect to an already running backend (loopback address only), for example through an SSH tunnel. |
| `BNQA_SCREENSHOT` | Desktop app saves a screenshot to this file after loading, then exits. |
| `BNQA_GPUS` | GPUs the job queue may use, e.g. `0,1`; `none` forces CPU. Default: all GPUs reported by `nvidia-smi`. |
| `HF_TOKEN` | Hugging Face access token for gated models (instead of `hf auth login`). |
| `CUDA_VISIBLE_DEVICES` | Hides GPUs from the backend. The job queue sets it for each worker to the GPUs it assigned. |
| `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` | Use only models already in the Hugging Face cache. |
| `HF_HOME` | Location of the Hugging Face model cache. |

### 15.2 Local or offline model folders

To use models you have already downloaded, or to work without internet:

1. Download each model folder (for example with `hf download Qwen/Qwen3-0.6B --local-dir /models/Qwen3-0.6B`).
2. Create `model_paths.json` in the workspace folder, or anywhere and point `BNQA_MODEL_PATHS` to it:

```json
{
  "qwen3_06b": "/models/Qwen3-0.6B",
  "gemma3_1b": "/models/gemma-3-1b-it",
  "qwen25_15b": "/models/Qwen2.5-1.5B-Instruct",
  "qwen3_17b": "/models/Qwen3-1.7B",
  "qwen3_4b": "/models/Qwen3-4B"
}
```

3. Restart the app. `doctor` lists the active folders, and the model grid labels those models "local weights".

Models without an entry are still downloaded from Hugging Face.

## 16. Troubleshooting

### 16.1 Common problems

**A job says "queued".** Another job is using the GPU (or the CPU slot). It starts automatically when a slot is free; its position is shown in the Jobs panel. An idle loaded model is unloaded automatically to make room.

**Llama or Gemma fails with 401/403.** Accept the licence and log in (Section 3.8).

**Mistral 7B runs out of memory.** Choose 4-bit weights, or set GPUs per job to 2 on a multi-GPU machine.

**The column mapping is wrong.** Change it in the mapping table before importing, or pass `--question`, `--answer`, `--final` on the command line.

| Problem | Cause and fix |
|---|---|
| `No module named torch` | The `bnqa` environment is not active. Run `conda activate bnqa` (the prompt shows `(bnqa)`), or use `scripts/start_web.sh`. |
| `conda: command not found` / `conda activate` fails | Run `conda init bash` (or `conda init powershell`) once and open a new terminal. On Windows, use the Miniforge Prompt. |
| `No module named bnqa` | Run commands from the project folder. |
| Environment creation is slow or cannot solve | Update conda (23.10+ uses libmamba), or use `mamba env create -f conda/environment-cuda.yml`. |
| sentencepiece or torch fails to install on old Linux | The pinned wheels need glibc 2.27 or newer (older systems such as CentOS 7 fail). Remove `sentencepiece` from the pip section of the environment file, add `sentencepiece` to its conda `dependencies` list (conda-forge builds support older systems), and recreate the environment; or use a newer OS. |
| `pip check` reports a conflict | Other packages were installed into `bnqa` by hand. Recreate it: `conda env remove -n bnqa`, then run the setup script. |
| `CUDA unavailable` | Check `doctor`, the NVIDIA driver and `CUDA_VISIBLE_DEVICES`; choose Device = CPU to continue on CPU. |
| CUDA out of memory | Use 4-bit weights, batch size 1, a shorter sequence length, fewer output tokens or fewer passages, or a smaller model. Click **Free model memory** before training. |
| Gemma: access error (401/403) | Accept the licence and log in on the backend machine (Section 3.8). |
| Gemma: "Non-finite validation loss" | Gemma overflows easily in FP16, which GPUs without BF16 (such as T4 and GTX-class cards) use. Train Gemma on a BF16-capable GPU or leave it out. |
| 4-bit option fails | 4-bit needs CUDA and bitsandbytes. Use native precision on CPU or on unsupported GPUs. |
| "No usable training samples" | All rows exceed the sequence length. Increase it, or split very long solutions. |
| "Need at least 3 independent source groups" | Add more independent exams or sources. Do not invent source IDs to split one exam. |
| Fine-tuned cells greyed out | No completed adapter for that model and the active dataset. Train it first. |
| RAG cells greyed out | Select or build an index for the active dataset. |
| RAG answers use unrelated examples | Inspect retrieved passages, try the hybrid retriever, or change the number of passages. |
| Answers cut off | Raise output tokens and keep prompt plus output within the context limit. |
| First answer slow, later answers fast | Expected: the first question loads the model and later ones reuse it. |
| "A job is already running" | Wait, or click **Cancel** in the Jobs panel. |
| Run marked "interrupted" | The process ended early: out of memory, crash, or server restart. Check the job log and start a new run. |
| Loss chart empty | No steps logged yet, or no run selected. |
| Desktop window blank on Linux | Start Electron with `--disable-gpu` (`npx electron . --disable-gpu`). |
| Desktop: "Backend did not start" | Create the `bnqa` environment, or set `BNQA_CONDA_ENV` to your environment's name, or `BNQA_PYTHON` to its Python (find it with `conda run -n bnqa python -c "import sys; print(sys.executable)"`). |
| Port already in use | Start with `--port 8766` and open that port. |
| Import fails for a large file | The browser limit is 28 MB; use `python -m bnqa.cli prepare FILE`. |

### 16.2 Where to look

1. The **Jobs** log of the failed job (select it in **Recent jobs**).
2. `jobs/<id>/output.log` and `result.json` in the workspace.
3. `chat_worker.log` for single answers and comparisons.
4. `python -m bnqa.cli doctor` for the environment.

### 16.3 Testing the installation with small test models

`tests/build_tiny_models.py` builds tiny random-weight models with the same architectures, a real Qwen vocabulary and the official chat templates, for testing the machinery without downloading the real models. It needs internet access to GitHub once:

```bash
conda activate bnqa
python tests/build_tiny_models.py /tmp/tiny
BNQA_TEST_MODEL_PATHS=/tmp/tiny/model_paths.json python -m unittest tests.test_models -v
```

These models produce meaningless text by design. Never use them for quality conclusions.

## 17. Limitations

- Text only: images, diagrams and handwriting are not read.
- Automatic checks cover final values (numbers, fractions, units, sets, simple algebra), arithmetic steps and consistency with the question's equation. Proofs, verbal explanations, geometry and multi-variable reasoning are not verified; the report says so.
- Confidence intervals reflect which questions are in the test set. Split-to-split variation needs repeated imports with other seeds and **Combine reports**; training-seed variation needs repeated training.
- A single job can span several GPUs by splitting layers (pipeline style); there is no data-parallel training across GPUs. Several jobs run in parallel, one per GPU.
- A worker stuck inside one very long GPU operation may have to be stopped forcibly after a minute; the run is then marked `interrupted` rather than `cancelled`, but it can still be resumed from its last checkpoint.
- The server is for a single local user. Keep it on the loopback address and use SSH for remote access.

## 18. Verification status

Version 1.2 was executed end to end on CPU with PyTorch 2.8.0, Transformers 4.56.2, PEFT 0.17.1 and Accelerate 1.10.1, using small test models built from the real Qwen3, Qwen2, Gemma 3, Llama, Phi-3 and Mistral model classes, vocabularies and chat templates (Section 16.3). Training (including cancel and resume in a separate worker process), LoRA on Phi's fused layers, adapter reload, streaming, all four modes, the 32-combination benchmark with sampling, intervals and resume, the job queue, column detection on several file layouts, the web interface in Chromium and the exported report were exercised. 56 automated tests pass. Raw modes with a loaded adapter were confirmed to be numerically identical to the base model.

For this conda edition, the environment files were checked for valid structure, and every pinned PyPI package was confirmed to have a Python 3.11 wheel for Linux, Windows and macOS. The setup and launch scripts were executed against a stand-in `conda` command, and the desktop app's discovery of the `bnqa` environment was tested with a real desktop launch. Creating the environments with real conda has not yet been done; it is the first step of the acceptance checklist.

Not yet verified: the real model checkpoints (including the gated Llama download), GPU, multi-GPU and 4-bit execution, hybrid retrieval, Windows and macOS, desktop installers, and the cloud notebook on a real cloud GPU. `docs/VALIDATION.md` in the package lists the details and an acceptance checklist.

## 19. Glossary

| Term | Meaning |
|---|---|
| Adapter | The small set of LoRA weights produced by training, applied on top of the unchanged base model. |
| BM25 | A keyword-based ranking method for search. |
| Chat template | The model-specific text format that wraps user and assistant messages. |
| Epoch | One full pass over the training set. |
| Greedy decoding | Always choosing the most likely next token; gives repeatable output. |
| Held-out / test split | Questions never used for training or retrieval, used only for evaluation. |
| LoRA | Low-Rank Adaptation: fine-tuning a small number of added parameters instead of the whole model. |
| QLoRA | LoRA on a model loaded in 4-bit precision to save memory. |
| RAG | Retrieval-augmented generation: adding retrieved reference passages to the prompt. |
| Token | The unit of text a model reads and writes; one word can be several tokens, especially in Bangla. |
| Validation loss | How well the model predicts answers in the validation split; lower is better. |
| Workspace | The folder where the app stores datasets, indexes, runs, jobs and reports. |

- **Bootstrap confidence interval**: a range computed by resampling the test questions many times; a 95% interval shows how much a score could move with a different set of questions of the same kind.
- **Sign test**: counts questions where one system is better or worse than another (ties ignored) and gives the probability of a split at least that uneven by chance.
- **Pass@k / majority vote (self-consistency)**: with k sampled answers per question, pass@k counts a question as solved if any answer is correct; majority vote uses the most common final answer.
- **Checkpoint**: saved training state (adapter weights, optimizer and scheduler state, step counter) from which training can resume.
- **KaTeX / MathML**: KaTeX converts LaTeX formulas into MathML, the web standard for mathematics that browsers display natively. It is bundled, so formulas work offline.
- **Job queue / GPU slot**: each GPU is one slot; jobs wait until enough slots are free.
