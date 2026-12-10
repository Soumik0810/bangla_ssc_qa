# Bangla-English QA Lab: Implementation Guide

Version 1.1 (conda edition) · Updated 30 September 2026

## 1. What this package delivers

The application takes a mixed Bangla and English QA dataset, creates isolated training, validation and test partitions, fine-tunes any of five small language models, and compares original and adapted models with and without retrieval. The web and desktop interfaces use the same Python backend, so the model behavior and saved reports are consistent between them.

The screenshots supplied for this project show spreadsheet columns named `Question_OCR`, `Answer_Image`, and `Answer_OCR`, with linked question images and Bangla mathematical worked solutions. The importer supports this OCR-text structure directly. A screenshot is not the complete dataset, so no user-data training, accuracy measurement or trained adapter could be produced during package construction.

Version 1.1 was executed end to end with PyTorch 2.8.0, Transformers 4.56.2, PEFT 0.17.1 and Accelerate 1.10.1 on CPU, using tiny random-weight stand-ins built with the real Qwen3, Qwen2 and Gemma 3 model classes, the real Qwen vocabulary and the official chat templates (`tests/build_tiny_models.py`). Training, adapter reload, all four modes, the 20-combination benchmark, the web interface in Chromium and the Electron window were exercised. Stand-in outputs are meaningless by design, so this verifies the software, not answer quality. See `VALIDATION.md`.

### Included and excluded

| Included | Not included in this delivery |
|---|---|
| Source for all five model integrations | Downloaded model weights |
| LoRA and QLoRA training code | Adapters trained on your data |
| Web interface and Electron desktop source | Compiled/signed desktop installers |
| BM25 and optional multilingual hybrid RAG | OCR extraction or image understanding |
| Evaluation and result exports | Claimed Bangla math performance numbers |
| Sample data and executed software tests, including real-model plumbing tests | CUDA/bitsandbytes execution and the real 0.6B–4B checkpoints (not runnable in the build environment) |

No hosted inference API key is required. A Hugging Face token is needed for the gated Gemma download after accepting its license. User QA data is processed locally by the backend. Hugging Face model downloads contact the model host; they do not constitute remote inference on your questions.

## 2. Model selection and meaning of the modes

| Model | Role in the experiment | Practical caveat |
|---|---|---|
| Qwen3 0.6B | Smallest checkpoint; first smoke run | May lack sufficient reasoning capacity for long math solutions |
| Gemma 3 1B IT | Alternate model-family baseline | Gated weights and Gemma terms; text-only 1B variant |
| Qwen2.5 1.5B Instruct | Earlier instruction-model baseline | Smaller multilingual coverage than Qwen3; Bangla quality must be measured |
| Qwen3 1.7B | Intermediate size comparison | More memory and compute than 0.6B |
| Qwen3 4B | Largest checkpoint in the set | Best treated as a server-side training candidate |

The official cards describe multilingual support for the Qwen3 and Gemma families; this is not proof of Bangla-English code-switching or mathematical correctness on your corpus. Three Qwen3 sizes make a controlled capacity comparison possible. There are five distinct checkpoints but only three model families.

| Interface label | Internal value | What it runs |
|---|---|---|
| Raw | `raw` | Published instruction/chat checkpoint plus task prompt |
| Fine-tuned | `finetuned` | Same base checkpoint plus your saved LoRA adapter |
| RAG + raw | `rag_raw` | Retrieved training passages added to the raw model prompt |
| RAG + fine-tuned | `rag_finetuned` | Retrieved training passages added to the adapted model prompt |

“Raw” is not a pretrained base checkpoint. Fine-tuning adapts an already instruction-trained model. RAG + fine-tuned reuses the ordinary QA adapter; this release does not separately train a retrieval-conditioned adapter. A missing adapter causes an explicit error or skipped benchmark row. The app never silently substitutes the raw model for a fine-tuned mode.

All Qwen3 inference and training prompts disable the optional thinking mode for consistent answer-only comparisons. Worked mathematical explanations can still appear in the answer. The code does not collect hidden reasoning traces.

## 3. Architecture and execution flow

| Stage | Module | Input → output |
|---|---|---|
| Import and audit | `bnqa/data.py` | XLSX/JSON/JSONL/CSV/TSV → normalized rows, manifests and splits |
| Index | `bnqa/retrieval.py` | Training rows → BM25 documents or hybrid vectors |
| Fine-tune | `bnqa/train.py` | Training and validation rows → adapter, loss logs, run manifest |
| Model execution | `bnqa/engine.py` | Model, mode, question and optional passages → answer and runtime measurements |
| Benchmark and compare | `bnqa/workflow.py` | Frozen test rows or one question × chosen model/mode cells → predictions and reports |
| Takeaways | `bnqa/insights.py` | Measured losses, answers and scores → key takeaways |
| Local API | `bnqa/server.py` | UI requests → one heavy subprocess job at a time |
| Browser UI | `web/` | Controls, loss chart, evidence view, report table and export |
| Desktop wrapper | `desktop/` | Local Python backend or SSH-forwarded backend → same interface in a native window |

Training, indexing, inference and evaluation are background subprocess jobs. The interface polls their status and output logs. A single server accepts one heavy job at a time to reduce GPU memory conflicts. Do not launch another backend or concurrent CLI training on the same GPU without managing resources yourself.

Interactive questions and single-question comparisons go to a persistent inference worker that keeps the last model (and its adapter) in memory, so only the first question with a model pays the load cost; the UI shows whether the load was reused. Training and benchmark jobs stop that worker first to free GPU memory, and **Free model memory** in Ask does the same manually. Raw and fine-tuned modes of one model share one loaded base: raw modes run with the adapter disabled, which a test confirms is numerically identical to the plain base model. A benchmark therefore loads each model once for all four modes, then unloads it. Any running job can be cancelled from the Jobs panel. Generation speed excludes model-loading time. Total request time includes retrieval, loading and generation. The system produces a complete answer at job completion; token-by-token streaming is not implemented.

## 4. Installation with conda

This edition uses a **conda environment**. Conda provides Python 3.11 and Node.js 22 (for the desktop app). Inside the environment, pip installs the exact pinned machine-learning stack: PyTorch 2.8.0, Transformers 4.56.2, PEFT 0.17.1, Accelerate 1.10.1 and the others listed in the environment files. PyTorch no longer publishes new releases to its own conda channel, so its official wheels are used. Everything lives inside the environment folder; nothing is installed system-wide and no administrator rights are needed.

### Install conda

Install **Miniforge** (recommended; it uses the free conda-forge channel) from https://conda-forge.org/download/. Miniconda or Anaconda also work; the environment files select conda-forge explicitly. Open a new terminal afterwards (on Windows: the **Miniforge Prompt**) and check `conda --version`.

### Environment files

| File | Use | PyTorch build |
|---|---|---|
| `conda/environment-cuda.yml` | Linux or Windows with an NVIDIA GPU | `torch==2.8.0+cu126` from the PyTorch CUDA 12.6 index, plus bitsandbytes for 4-bit |
| `conda/environment-cpu.yml` | Linux or Windows without a suitable GPU | `torch==2.8.0+cpu` |
| `conda/environment-macos.yml` | macOS (Apple silicon or Intel) | `torch==2.8.0` (runs on CPU in this app) |
| `conda/environment-demo.yml` | Demo mode and data preparation only | none |

All create an environment named `bnqa` (the demo one is `bnqa-demo`). The CUDA runtime ships inside the PyTorch wheel: no system CUDA toolkit or conda `cudatoolkit` package is needed, only an NVIDIA driver that supports CUDA 12.6.

### Linux GPU server (for example an RTX A6000)

```bash
bash scripts/conda_setup.sh cuda
conda activate bnqa
python -m bnqa.cli doctor
python -m bnqa.cli serve --port 8765
```

`scripts/conda_setup.sh` creates the environment (or updates it with `--prune` if it already exists), runs `pip check` and `doctor`, and records `installed-environment-bnqa.txt` (pip freeze) and `conda/environment-bnqa.lock.yml` (conda export) for reproducibility. The same can be done by hand:

```bash
conda env create -f conda/environment-cuda.yml
conda activate bnqa
```

A user-space environment cannot repair an old host NVIDIA driver. The pinned sentencepiece wheel needs glibc 2.27 or newer; on older distributions (for example CentOS 7) see Troubleshooting.

Optionally choose one GPU and move caches to a spacious directory:

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/absolute/path/to/your/model_cache
export BNQA_HOME=/absolute/path/to/your/qa_workspace
python -m bnqa.cli serve
```

`BNQA_HOME` stores datasets, indexes, adapters and reports. `HF_HOME` stores downloaded model files. Allow substantial storage for five models. To make these settings permanent for the environment: `conda env config vars set -n bnqa HF_HOME=/path BNQA_HOME=/path`, then re-activate.

### CPU-only Linux

```bash
bash scripts/conda_setup.sh cpu
conda activate bnqa
python -m bnqa.cli serve
```

Select CPU and native precision in the interface. CPU uses float32; 4-bit is CUDA-only. Start with Qwen3 0.6B and a short output limit. CPU training works but may be very slow.

### Windows

In the **Miniforge Prompt** (or any PowerShell after `conda init powershell`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\conda_setup.ps1 -Profile cuda
conda activate bnqa
python -m bnqa.cli doctor
python -m bnqa.cli serve
```

Use `-Profile cpu` without a compatible NVIDIA GPU. If script execution is restricted by policy, run `conda env create -f conda\environment-cuda.yml` directly.

### macOS

```bash
bash scripts/conda_setup.sh macos
conda activate bnqa
python -m bnqa.cli serve
```

Apple GPU (MPS) acceleration is not implemented; models run on CPU.

### Updating, removing and moving the environment

- Update after changing an environment file: `conda env update -n bnqa -f conda/environment-cuda.yml --prune` (or rerun the setup script).
- Remove: `conda env remove -n bnqa`. The workspace (`BNQA_HOME`) and model cache (`HF_HOME`) are separate and are not deleted.
- Another machine: use the same environment file. The `.lock.yml` export records exact versions from a working machine.
- Another environment name: `bash scripts/conda_setup.sh cuda myname`, then set `BNQA_CONDA_ENV=myname` for the launch scripts and desktop app.

### Gemma access

Visit the official `google/gemma-3-1b-it` model page, review and accept its terms, then authenticate in the backend environment:

```bash
conda activate bnqa
hf auth login
```

Do not put your token in source files, configuration examples, reports or screenshots. Other selected checkpoints are publicly downloadable, subject to their published licenses.

### Offline use

Run the desired models and hybrid encoder once while online to populate the cache. Then set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Offline mode fails if a required model, tokenizer or revision was never cached. No cloud fallback is provided.

Alternatively, point the app at local folders (for example weights copied from another machine) with a JSON map of model key to folder, either in `<workspace>/model_paths.json` or via `BNQA_MODEL_PATHS` (a file path or inline JSON):

```json
{"qwen3_06b": "/data/models/Qwen3-0.6B", "gemma3_1b": "/data/models/gemma-3-1b-it"}
```

`python -m bnqa.cli doctor` lists the active overrides, and the model grid marks them "local weights".

## 5. Preparing your spreadsheet or JSON

### Minimal schema

```json
[
  {
    "id": "SSC_BAR_GM_2023_Q01",
    "Question_OCR": "যদি 2x + 6 = 10 হয়, x এর মান নির্ণয় কর।",
    "Answer_OCR": "উভয় পাশ থেকে 6 বিয়োগ করলে 2x = 4। তাই x = 2।",
    "source_id": "SSC_BAR_GM_2023",
    "Question_Image": "SSC_BAR_GM_2023_Q01.png",
    "Answer_Image": "SSC_BAR_GM_2023_A01.png",
    "final_answer": "2"
  }
]
```

The example explains a record, but import requires at least 10 valid unique QA rows and 3 independent source groups. Use real, sufficiently diverse training data for experiments. The bundled 30-row illustrative sample is intentionally small and repetitive and cannot establish generalization performance.

### Columns

| Field | Required? | Purpose |
|---|---|---|
| `Question_OCR` / mapped question column | Yes | Question text |
| `Answer_OCR` / mapped answer column | Yes | Reference worked answer |
| `source_id` / mapped group column | Strongly recommended | Exam, chapter or original-document grouping |
| `id` | Optional | Stable unique QA identity; generated from content if absent |
| `Question_Image`, `Question_Images` or `Images` | Optional | Filename-derived grouping fallback; no image download |
| `Answer_Image` | Optional | Provenance metadata |
| `final_answer` | Optional | Human-curated concise final answer for exact-final-answer scoring |
| `relevant_ids` | Optional | Known relevant TRAIN row IDs for retrieval metrics; list or comma-separated IDs |

Generic `question` and `answer` names work as fallbacks. Use the UI mapping controls for other names. JSON may be a row array or contain an array under `data`, `rows` or `Sheet1`. JSONL is one object per line. XLSX defaults to its first active sheet, or select a named sheet. The importer does not support legacy binary `.xls`, PDF or screenshots.

### Source grouping and leakage control

The importer preserves Unicode with NFC normalization; it does not replace Bangla numerals, strip operators, transliterate text, or use aggressive ASCII cleanup. Exact question-answer duplicates are removed. Empty QA rows are rejected and reported.

Rows are joined into connected groups when they share a source ID OR an identical normalized question. This keeps identical questions with differing answers in one partition, even when their source labels differ. Groups are shuffled with a fixed seed and assigned approximately 80/10/10 by group count. The row ratios may differ if exams contain different numbers of questions. At least one validation and test group is required.

Without explicit source IDs, a filename such as `SSC_BAR_GM_2023_Q01.png` yields `SSC_BAR_GM_2023`. If no recognizable filename exists, the fallback groups identical questions only and emits a warning. This does not catch paraphrases or near-duplicates. Add reliable source IDs and manually inspect repeated templates, versions and OCR variants. Do not assign random row-level source IDs just to defeat leakage checks.

In math datasets, grouping by exam alone can still leave nearly identical textbook exercises across exams. Consider stronger groups by original problem, textbook source or problem-template family for a harder generalization test. Decide your grouping policy before looking at test results.

### OCR and mathematical integrity

Review minus versus hyphen, superscripts, fractions, square roots, inequalities, set membership, subscripts, decimal points and the difference between Bengali and Latin digits. Preserve multiline solutions. Normalize expressions only after manual review. Do not automatically remove “unusual” characters from mathematical text.

The visible sheet includes multi-part questions. This release keeps each row as one QA example. Splitting subparts can be useful, but retain the common statement and source group so related subparts do not leak between splits. A diagram-dependent problem needs a faithful text description or a separate vision pipeline. These five text models cannot inspect linked images.

## 6. Retrieval-augmented generation

Choose **BM25** to use lexical retrieval with no embedding download. Bengali script segments, Latin words, numbers and mathematical operators contribute to matching. This is useful for mixed-script questions, but does not understand paraphrases or translate Bangla into English.

Choose **Hybrid** for multilingual E5 embeddings combined with BM25 through reciprocal-rank fusion. The encoder is `intfloat/multilingual-e5-small`, with the required `query: ` and `passage: ` prefixes. It runs on CPU to keep GPU memory available for the language model. Hybrid chunks use 384 E5 tokens with 64-token overlap, below the encoder's 512-token limit. BM25-only chunks use 1,100 characters with 200-character overlap. Indexes are separate for the two methods.

Only the training split is indexed. Every passage records its row ID and source ID. Retrieval searches question-and-answer examples from training. This is a QA-example knowledge base, not a textbook ingestion pipeline. The UI displays the passages actually included in the final prompt, not merely all candidates retrieved.

The configured top-k defaults to 3. If the prompt exceeds the context budget, the app drops the lowest-ranked complete passages until it fits. It refuses a question that remains too long rather than silently chopping off its beginning. RAG similarity scores are ranking values, not calibrated confidence or correctness probabilities.

The model receives instructions to treat retrieved text as untrusted reference data and cite labels such as `[S1]`. The app does not enforce or verify citation correctness. Irrelevant retrieved worked solutions can harm reasoning. Inspect retrieval relevance separately from answer similarity.

This release does not add an external document corpus through the UI. For a future textbook corpus, define its provenance and evaluation exposure policy separately before integrating it.

## 7. Training step by step

1. Import and audit the actual dataset. Correct OCR and source IDs before an important run.
2. Select Qwen3 0.6B initially. Choose CUDA and native precision on a sufficiently large GPU, or CUDA 4-bit for QLoRA.
3. Start with one epoch, a sequence length that covers your rows, batch size 1 and LoRA rank 8 for an environment smoke run.
4. Review the manifest's `train_used`, `validation_used`, and excluded row IDs. Long mathematical solutions are excluded in full if they exceed the token budget. No partially clipped answer is trained.
5. For the actual experiment, choose hyperparameters using validation results. The default is 3 epochs, learning rate 2e-4, batch size 1, accumulation 8, rank 8, alpha 16, dropout 0.05 and 1,024 total tokens.
6. Watch the progress bar (step, total and estimated time left) and the measured train/validation loss in the Train panel. Cancel from the Jobs panel if needed; the run is marked cancelled and never offered as an adapter.
7. After completion, select the saved adapter in Ask. Run the held-out comparison only after fixing your model-selection procedure.
8. Use Train all five sequentially to repeat the same configuration across checkpoints. Each model gets its own worker, run folder and adapter. Check each run; a gated-download failure does not create a valid adapter.

### Training implementation

LoRA targets the attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) by default; **All linear layers** also adapts `gate_proj`, `up_proj` and `down_proj` for stronger adaptation at roughly 2–3× the trainable parameters. The base weights remain frozen. QLoRA additionally loads base weights in NF4 with double quantization and uses PEFT's k-bit preparation. Gradient checkpointing reduces activation memory. CUDA compute uses bfloat16 when supported, otherwise float16; CPU uses float32.

Loss is causal cross-entropy over assistant answer tokens. Prompt and padding labels are `-100`. Each model's chat template is used, and the code checks that the training answer follows the exact inference prompt. A template mismatch fails explicitly. No tokenizer vocabulary is rewritten.

Validation loss is measured before training, at each epoch, and at the end. The adapter from the lowest-validation-loss checkpoint is saved to `adapter/`. Intermediate checkpoints (which include optimizer state several times the adapter size) are deleted afterwards unless the configuration sets `"keep_checkpoints": true`. The training manifest records hyperparameters, dependency versions, dataset hash, model revision, excluded samples, duration, parameter counts and CUDA allocated-memory peak when available.

The run also measures how many characters each tokenizer packs into one token for each script on your own rows. Bangla typically costs far more tokens than English, which matters for sequence-length and output budgets. The UI's takeaways are computed from the run: validation-loss change, overfitting (validation loss rising after its best epoch), a large train/validation gap, excluded long rows with the 95th-percentile row length, tokenizer cost by script, small-data warnings, trainable-parameter share and duration. Reduced loss alone does not establish improved math correctness. Different tokenizers make cross-model loss values inappropriate as a direct quality ranking; compare loss within a model, and evaluate all models on the same held-out questions.

### Sequence-length fairness

The same token cap can exclude different rows for different model tokenizers. Review coverage for all five models. Prefer a cap that retains the intended training set on each model, or explicitly construct and document a common retained subset. Do not describe different training subsets as a strictly controlled model comparison.

Automatic resume from interrupted checkpoints is not exposed; start a new run after a cancelled or interrupted job. There is no multi-GPU DDP launcher in this release.

## 8. Inference and evidence inspection

Choose a dataset, model and mode. Fine-tuned modes require a completed adapter associated with exactly that model and dataset. RAG modes require a matching index. The same UI choices apply in the desktop app.

Set output-token and context budgets separately. Default output is 256 tokens; long worked solutions may need 512–1,024. Total prompt plus output reservation must fit the context limit. The configurable limit goes up to 32,768 tokens; stay within what the model and your GPU memory support.

Temperature 0 uses greedy generation. Higher temperatures enable sampling with top-p 0.9. Benchmarks force temperature 0 regardless of the interactive value. Greedy outputs are repeatable within a fixed environment, but different kernels, dependency versions or hardware can still change results.

The result shows the answer, actual included passages, generation seconds, loading seconds, output-token count, tokens/second and GPU allocated-memory peak when applicable. If output reaches the token cap, the takeaway warns that the solution may be incomplete. CUDA memory is PyTorch-allocated memory, not whole-process resident memory reported by every system tool.

Per-answer takeaways are measured, not generic: whether the answer kept the question's dominant script, the extracted `<final>` value, which retrieved passages were cited, whether the answer copies long phrases from a retrieved solution, dropped passages, truncation, and load reuse.

**Compare this question across models and modes** (below the answer) runs one question through any cells of the 5 × 4 grid and shows the answers side by side, with takeaways on final-answer agreement, speed, language drift and truncation. Cells are greyed out until the model has an adapter (fine-tuned modes) or an index is selected (RAG modes).

No scalar “confidence score” is fabricated. A well-written answer, a retrieval match and a high similarity metric are not calibrated evidence that a mathematical solution is correct.

## 9. Evaluating all 20 combinations

The Benchmark tab's grid allows any subset of the 20 cells; click a model or mode heading to toggle a whole row or column. All completed combinations use the same saved test IDs. The newest completed adapter for each model and dataset is chosen automatically. For a reproducible specific adapter choice, use the CLI `adapters` map in the benchmark configuration.

For each model with an adapter, benchmark raw and adapted modes use the recorded base revision. Unadapted models use their downloaded main revision, which is recorded in prediction metadata. Preserve the report, manifests and environment freeze for later reproduction.

### Metrics implemented

| Metric | Definition and interpretation |
|---|---|
| Exact match | Case-folded, NFC and whitespace-normalized full-answer string equality; citation labels are removed |
| Token F1 | Multiset overlap F1 over the application's Unicode/script/operator tokenizer |
| Character F1 | Multiset character-overlap F1 after space removal; NOT chrF or a semantic metric |
| Final-answer exact | Optional equality of generated `<final>...</final>` content to human `final_answer`; missing tags score zero |
| Retrieval recall | Fraction of supplied gold `relevant_ids` present in actually included passage row IDs |
| Retrieval MRR | Reciprocal rank of the first relevant included passage, only with supplied relevance labels |
| Generation seconds | Measured model generation time, excluding model load and retrieval |
| Tokens/second | Generated-token count divided by generation time; tokenizers differ across models |
| Peak GPU GiB | Per-query CUDA allocated-memory peak; summary is the mean of those query peaks |
| Total seconds | Per-request time including retrieval setup, loading when needed and generation |

The report also provides question-script slices: `bangla_script`, `mixed_script`, and `latin_or_other`. These are character heuristics. A Bangla question containing the variable `x` can be marked mixed; this is not a reliable linguistic code-switch classifier.

For exact final-answer scoring, `1/2` and `0.5` are different strings. Symbolic equivalence, proof validity, constraint satisfaction, units and numerical tolerance are not automatically checked. BLEU, ROUGE, BERTScore and LLM-judge scores are not implemented in this version. The available metrics are named precisely to avoid implying those algorithms.

### Automatic takeaways

Takeaways rank on final-answer accuracy when every completed combination has `final_answer` references, otherwise on token F1. They name a winner only when one exists: ties and all-zero results are reported as such, and the heatmap uses a neutral colour when all values are equal. They add the best mode per model; the mean effect of fine-tuning, RAG, and both, with question-level counts of better/worse/tied answers; the best combination per script slice; a speed/quality alternative within 0.02 of the best score; language fidelity; truncation; retrieval recall when labelled; and a small-sample warning below 30 questions. Failed, skipped or partial combinations are not ranked as successful measurements. The report still retains their reasons and any partial predictions for diagnosis.

These are exploratory single-seed comparisons. They do not include confidence intervals or significance tests. Before making a paper-level claim, repeat training with multiple seeds, collect blinded human ratings, and investigate OCR and retrieval failures. A small positive metric delta is not sufficient evidence of improvement.

### Suggested human review sheet

For each held-out prediction, record: question ID, model, mode, final answer correct/incorrect/indeterminate, solution steps correct/incorrect, OCR issue present, required diagram missing, evidence relevant, citation supported, language appropriate, and reviewer notes. Have a second reviewer adjudicate a subset. Keep test review separate from hyperparameter selection.

## 10. Results and saved artifacts

| Location under `BNQA_HOME` | Contents |
|---|---|
| `datasets/<id>/` | Train/validation/test JSON and import manifest |
| `indexes/<id>/` | Passage JSON, retrieval manifest and optional NumPy vectors |
| `runs/<id>/` | Training manifest (with takeaways and tokenizer profile), metrics JSONL, progress JSON and adapter |
| `jobs/<id>/` | Request, status, output log and result JSON |
| `reports/<id>/` | Full benchmark JSON, CSV summary, standalone HTML, Markdown takeaways |
| `uploads/<id>/` | Original uploaded dataset bytes |

All data remains in this workspace unless you copy or export it. Logs and prediction files may contain private QA text; manage them accordingly. No automatic cloud backup or deletion UI is included. The dataset is content-addressed; importing the same content and split seed reuses the same ID.

Interactive answers export as JSON. Benchmark exports include per-question predictions and references in the full JSON; CSV contains aggregate rows. Training results and live losses can be read in the UI and directly from the run directory. The web interface renders equations as preserved plain text rather than a LaTeX typesetting engine.

## 11. Desktop and remote A6000 workflow

### Run desktop from source

Node.js 22 comes with the conda environment, so no separate Node installation is needed. From the project root:

```bash
bash scripts/start_desktop.sh          # Windows: powershell -File scripts\start_desktop.ps1
```

The script runs `npm install` on first use, points the app at the environment's Python and starts it. Manually, with the environment active:

```bash
conda activate bnqa
cd desktop
npm install
npm start
```

When `BNQA_PYTHON` is not set, the desktop app looks for the conda environment named by `BNQA_CONDA_ENV` (default `bnqa`): first the active environment, then the `envs` folder of common conda installations (Miniforge, Miniconda, Anaconda, Mambaforge, `~/.conda`, `/opt/conda`, and on Windows `%LOCALAPPDATA%` and `C:\ProgramData`). This lets a packaged desktop app started from an icon find the environment without extra settings.

Electron is pinned to 44.5.0 and electron-builder to 26.15.3. Keep the generated package lock and update both deliberately. `npm run smoke` launches the app, waits for the backend, saves a screenshot to the temp folder and exits, which is a quick installation check. If a GUI-less or GPU-less Linux display shows a blank window, start Electron with `--disable-gpu` (e.g. `npx electron . --disable-gpu`). The renderer uses context isolation, a sandbox, no Node integration and no arbitrary external navigation.

For a desktop preview without model dependencies:

```bash
BNQA_DEMO=1 npm start
```

Set `BNQA_PYTHON` to the full Python interpreter path if `python3` is not the environment you want. Windows example appears in the README. macOS can run the CPU backend with a compatible native PyTorch installation, but MPS acceleration is not implemented or tested.

### Share one workspace between browser and desktop

By default, browser runs save under the project directory and desktop runs save in the operating system's application-data directory. To share one dataset and adapter collection, set `BNQA_HOME` to the same absolute folder before launching either. Run only one backend for that workspace. Alternatively, set `BNQA_URL=http://127.0.0.1:8765` to have the desktop attach to an already running web backend.

### Use your server from a laptop

On the A6000 server, start the backend bound to loopback:

```bash
conda activate bnqa
CUDA_VISIBLE_DEVICES=0 python -m bnqa.cli serve --port 8765
```

From the laptop:

```bash
ssh -N -L 8765:127.0.0.1:8765 your_user@your_server
```

Open <http://127.0.0.1:8765> in the laptop browser, or start the laptop desktop app:

```bash
BNQA_URL=http://127.0.0.1:8765 npm start
```

The desktop accepts only localhost URLs. SSH handles transport and authentication. File uploads made in the laptop UI are stored on the server because that is where the backend runs. No laptop GPU is required for this arrangement.

### Build installers

From `desktop/`, run `npm run dist`. Electron Builder packages the UI and Python source as extra resources and builds for the current OS. Python, CUDA, ML dependencies and model weights are not embedded. Install them separately and point `BNQA_PYTHON` to the correct environment.

This delivery does not include prebuilt `.exe`, `.dmg` or `.AppImage` files. Linux desktop systems need the libraries required by Electron. On a headless server, use the browser/SSH workflow rather than installing a GUI. Do not disable Electron's sandbox to work around a host configuration problem.

Wait for active jobs to finish before closing the owning desktop app or stopping the backend. The desktop blocks a normal window close while its backend reports an active job. A forced OS termination can interrupt status tracking, and a child worker may continue; inspect processes and logs before restarting.

## 12. Hardware starting points

These are initial configuration choices, not measured speed or memory promises.

| Hardware | Initial workflow |
|---|---|
| Core i5, no suitable GPU | Demo and BM25 immediately; real inference with Qwen3 0.6B on CPU, short outputs |
| GTX 1650 Ti, 4 GB | Start with 0.6B inference; cautiously test CUDA 4-bit with short context; use the server for full training |
| RTX A6000 | Run one model at a time; LoRA or QLoRA, batch 1 initially, raise sequence length only after memory checks |
| Multiple A6000 GPUs | Choose one with `CUDA_VISIBLE_DEVICES`; this release does not implement distributed training |

Weights alone require roughly two bytes per parameter at 16-bit precision or four bytes per parameter in float32. That excludes activations, KV cache, gradients, optimizer state, adapter parameters, quantization metadata and framework overhead. Do not size training memory from parameter-count arithmetic alone. 4-bit loading also does not make every tensor 4-bit.

For a 4 GB laptop, avoid promising that all five models can train locally. The server-backend and laptop-desktop arrangement is the practical path for the full experiment.

## 13. Command-line use and reproducibility

Import:

```bash
python -m bnqa.cli prepare /absolute/path/Dataset.xlsx \
  --question Question_OCR --answer Answer_OCR --group source_id
```

Copy the returned dataset ID into the JSON examples under `data/`. For indexing, a configuration can contain:

```json
{"dataset":"YOUR_DATASET_ID","method":"bm25"}
```

Save it as `index.json`, then run:

```bash
python -m bnqa.cli index --config index.json
python -m bnqa.cli train --config data/train_config.example.json
python -m bnqa.cli train_all --config data/train_config.example.json
python -m bnqa.cli chat --config data/chat_config.example.json
python -m bnqa.cli compare --config compare.json   # one question, several models/modes
python -m bnqa.cli benchmark --config data/benchmark_config.example.json
```

The example files contain explicit placeholder IDs; edit them before execution. For `finetuned` or `rag_finetuned`, add `"adapter": "run_..."` to the chat config. A benchmark can pin adapters by model:

```json
{"adapters":{"qwen3_06b":"run_YOUR_ID"}}
```

A `compare` or `benchmark` config may give `"combos": [["qwen3_06b","raw"],["qwen3_4b","rag_finetuned"]]` instead of `models` × `modes`. Progress messages go to stderr, so stdout is always the JSON result and can be piped to other tools.

CLI calls execute directly, without the server's job lock. Do not run them concurrently with a UI training job on the same GPU. Keep the original file, dataset manifest, model revision, run manifest, report, `installed-environment-bnqa.txt`, `conda/environment-bnqa.lock.yml` and generated desktop package lock. GPU numerical determinism is not guaranteed across environments.

## 14. Troubleshooting

| Symptom | Response |
|---|---|
| `No module named torch` | Run full setup and launch with that environment's Python; demo needs no torch |
| Gemma HTTP 401/403 | Accept model terms with the correct account and run `hf auth login` on the backend machine |
| CUDA unavailable | Check `doctor`, selected GPU and driver; use the CPU wheel only for CPU mode |
| CUDA out of memory | Reduce sequence/output length, use batch 1, reduce top-k, try QLoRA and a smaller checkpoint |
| BF16 unsupported | The code falls back to FP16 on CUDA; do not force BF16 on the GTX 1650 Ti |
| Gemma: "Non-finite validation loss" | Gemma overflows easily in FP16 (T4, GTX-class GPUs). Train Gemma on a BF16-capable GPU (A6000, L4, A100) or skip it |
| No GPU on your computer | Use `notebooks/train_on_cloud_gpu.ipynb` on Colab/Kaggle, download the workspace and open it locally with `BNQA_HOME` |
| bitsandbytes kernel error | Verify the pinned stack and GPU support; use native precision on A6000 or CPU fallback |
| No usable training rows | Review excluded IDs and increase sequence length, or curate complete smaller subproblems |
| Fewer than 3 groups | Supply genuinely independent exams/sources; do not weaken grouping for convenience |
| No adapter for selected model | Complete training for that exact model and dataset; do not rename another adapter |
| RAG uses unrelated examples | Inspect passages, try hybrid retrieval and tune top-k on validation data |
| Answer is cut off | Increase output budget while keeping total tokens within context limit |
| Blank loss chart | No measured metrics yet, or choose a run with logs |
| Native desktop fails on headless Linux | Use the web interface through SSH; no server GUI is necessary |
| sentencepiece or torch fails to install on old Linux | The pinned wheels need glibc ≥ 2.27. Remove `sentencepiece` from the pip section, add `sentencepiece` to the conda dependencies (conda-forge builds for older systems), recreate the environment; or use a newer OS image |
| `conda activate` does nothing or fails | Run `conda init bash` (or `conda init powershell`) once and open a new terminal; on Windows use the Miniforge Prompt |
| Environment solve is slow | Use conda 23.10+ (libmamba solver is the default) or `mamba env create -f …` |
| `No module named bnqa` | Run commands from the project folder, with the `bnqa` environment active |
| Desktop cannot find Python | Set `BNQA_CONDA_ENV` to your environment name, or `BNQA_PYTHON` to its python (`conda run -n bnqa python -c "import sys;print(sys.executable)"`) |
| Port occupied | Choose `--port 8766` and use that same port in your browser/tunnel |
| UI says another job is running | Wait, or press Cancel in the Jobs panel; one job runs at a time |
| First answer slow, later ones fast | Expected: the first question loads the model; the warm worker keeps it loaded until a training/benchmark job or **Free model memory** |
| Desktop window blank on Linux | Start Electron with `--disable-gpu`; this affects virtual or GPU-less displays |
| Run shows "interrupted" | The process ended early (crash, out of memory, server restart); check the job log and start a new run |

## 15. Validation scope and next experiments

The delivered automated suite covers Unicode handling, source-group isolation, deterministic splits, duplicate-question grouping, rejection audits, input formats including XLSX, index isolation, BM25 retrieval, answer-only masking with a test tokenizer, metric definitions, identifier validation, orchestration of all 20 combinations using a fake engine, missing-adapter reporting, HTTP origin/token checks and a demo import→index→query flow.

Real tokenizers, five neural checkpoints, adapter training/reload, CUDA kernels, hybrid embeddings, browser rendering and native Electron packaging still require target-environment verification. The environment used to prepare this package had no PyTorch/model weights and no browser executable. No model benchmark numbers are presented as if these tests had occurred.

After uploading the actual dataset, the next concrete sequence is: inspect schema and source groups; audit OCR and diagrams; run one real 0.6B training/inference smoke test on your target machine; train all five; evaluate all 20 combinations; review math correctness; repeat promising settings with additional seeds. Keep the test partition fixed and untouched during tuning.

## 16. Primary references

Official pages consulted for model identifiers, template support, training APIs and installation choices:

- Qwen3 0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- Qwen3 1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- Qwen3 4B: https://huggingface.co/Qwen/Qwen3-4B
- Qwen2.5 1.5B Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Gemma 3 1B IT: https://huggingface.co/google/gemma-3-1b-it
- Multilingual E5 small: https://huggingface.co/intfloat/multilingual-e5-small
- PEFT quantization guide: https://huggingface.co/docs/peft/developer_guides/quantization
- Transformers Trainer 4.56.2: https://huggingface.co/docs/transformers/v4.56.2/en/main_classes/trainer
- Official PyTorch previous-version installation commands: https://pytorch.org/get-started/previous-versions/
- Electron security guidance: https://www.electronjs.org/docs/latest/tutorial/security

Model cards are maintained by their authors and may change. The software records downloaded checkpoint revisions where available. Confirm each model's license and any redistribution conditions before distributing adapted weights.
