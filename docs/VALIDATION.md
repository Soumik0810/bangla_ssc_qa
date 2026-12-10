# Validation record (version 1.2, conda edition)

Date: 30 September 2026. Environment: `build-environment.json`. Full test log: `test-output.txt`.

## Version 1.2 (this release)

**Executed and passing (56 automated tests, log in `test-output.txt`):**

- Eight model families on real Transformers classes with real vocabularies and chat templates: Qwen3, Qwen2, Gemma 3, Llama 3.2 (official template, fixed date), Phi-3 architecture (fused `qkv_proj`/`gate_up_proj` LoRA targets), Mistral (`[INST]` template). Prompt/answer alignment for all eight; a Phi-family LoRA run trained to completion.
- Streaming: streamed text equals the final decoded answer; a set stop event ends generation with `KeyboardInterrupt`.
- Cancellation and resume: a real worker process was cancelled through the flag file mid-training, exited with code 130, recorded `cancelled` and `resumable`; the run then resumed from its checkpoint to completion with no duplicated logged steps. Benchmarks interrupted after 3 answers resumed without re-answering any question.
- Job queue: with two GPU slots, two jobs started in parallel on different GPUs, a queued job was cancelled immediately, and a two-GPU job waited for both slots. Cleanup after a failed job touches only that job's records.
- Column alignment: Alpaca, OpenAI chat, ShareGPT, Bangla headers, meaningless headers (`col1…`), semicolon CSV, UTF-16 TSV, SQuAD-style nesting, overrides and unknown-column errors. Final answers derived only from labelled lines or `x = value`.
- Maths checking: 15 equivalence cases (fractions, Bangla digits, LaTeX, rounding, symbolic, sets, ±, units, percent, currency, equations), 4 non-equivalence cases, hostile inputs (`9^9^9^9`, 500 nested parentheses, 10,000-character input, Python code) rejected in well under 2 seconds; step checking in English and Bangla; question substitution.
- Statistics: bootstrap intervals reproducible with a fixed seed; exact sign test values; paired intervals.
- Web interface in Chromium under the real content-security policy: no console errors; KaTeX and `render.js` load; Bangla CSV mapped correctly and imported with split seed 7; LaTeX answers render as MathML with no visible `$`, while prices such as "$5" stay text; heatmap shows 95% intervals; paired comparisons and question-by-question views render; the exported HTML report renders 16 formulas offline with no errors. Hostile answer text (`\href{javascript:…}`, `<img onerror>`) produced no links, images or scripts.

**Bugs found by execution and fixed in 1.2:** workers could not find their job folder when the workspace path changed at runtime; the recursive answer renderer reused one global regular expression and could freeze the page on bold text; cancellation did nothing in processes started with SIGINT ignored (for example `nohup … &`), fixed by restoring Python's handler in the cancel watcher; the report selector never auto-selected a report (present since 1.0); a table cell containing an escaped pipe broke the DOCX manual build.

**Not executed in 1.2:** real checkpoints (Llama's gated download included), GPU, multi-GPU and 4-bit execution, real `nvidia-smi` slot detection (tested with `BNQA_GPUS`), Windows cancellation (the flag-file mechanism is the same code path on every OS, but it was run on Linux only), and the desktop app with the new interface.

## Version 1.1 record

### Summary

The software was executed end to end with the pinned ML stack on CPU, using stand-in models. **No real checkpoint was downloaded, trained or evaluated**, and no statement in this package describes the answer quality of any of the five models on Bangla mathematics. That requires running the app on your data and hardware.

### Why stand-in models

The build sandbox had 1 CPU core, 3–4 GB RAM, no GPU and no access to Hugging Face, so the real 0.6B–4B checkpoints could not be downloaded or run. `tests/build_tiny_models.py` builds five small random-weight models that exercise the same code as the real ones:

| Stand-in for | Model class | Tokenizer | Chat template |
|---|---|---|---|
| Qwen3 0.6B / 1.7B / 4B | `Qwen3ForCausalLM` (3 sizes) | Real Qwen2-family byte-level BPE vocabulary (llama.cpp `ggml-vocab-qwen2.gguf`) | Official Qwen3 template, non-thinking mode |
| Qwen2.5 1.5B | `Qwen2ForCausalLM` | Same Qwen vocabulary | Official Qwen2.5 template |
| Gemma 3 1B | `Gemma3ForCausalLM` | SentencePiece vocabulary stand-in (not Gemma's) | Gemma 3 text-path template |

Differences from the real models: random weights, tiny dimensions, and for Gemma a different vocabulary. Qwen3's `<think>` tokens have different IDs than in the real tokenizer.

### Executed and passing

- **36 automated tests** (`python -m unittest discover -s tests`): data import/splitting/leakage, retrieval, metrics, HTTP security (token, origin), demo flow, 20-combination orchestration, takeaway logic (overfitting, drift, copying, ties, paired better/worse counts), and 5 real-model tests.
- **Real-model tests** (`tests/test_models.py`):
  - chat templates align between training and inference for all five tokenizers, and answer supervision ends on the turn terminator;
  - LoRA training completes, validation loss falls, optimizer checkpoints are removed, takeaways are produced;
  - raw mode with the adapter disabled is **numerically identical** (max logit difference 0.0) to the plain base model, while the enabled adapter changes logits;
  - one engine serves all four modes with one base load (cold-load pattern `[T, F, T, F, F]`), and raw output is unchanged after attaching an adapter;
  - single-question comparison across models skips cells without an adapter.
- **CLI end to end:** prepare → index → `train_all` (all five, 2 epochs, all-linear LoRA) → 20-combination benchmark (80 generations) → compare. Validation loss fell for all five stand-ins (1.6–7.3%). Initial losses matched ln(vocabulary size), confirming loss is taken over answer tokens only. The notebook's `cli()` helper flow was replayed locally.
- **Web UI in Chromium (Playwright):** single answers in all modes, warm-model reuse (second question 0.17 s generation, model load "reused"), side-by-side comparison, benchmark from grid selection with heatmap and takeaways, live training progress bar, cancellation (job and run marked cancelled), dark theme and a 400 px mobile viewport. No console or page errors.
- **Electron desktop:** `electron . ` with `BNQA_SCREENSHOT` in demo mode and full mode (stand-in weights) under Xvfb with `--disable-gpu`: backend started by the app, UI loaded, screenshot saved, clean exit (code 0).

### Conda edition: what was checked

Conda was not installed in the build environment and both conda package servers (conda-forge and the Anaconda repository) were unreachable, so **no conda environment was created**. Instead:

- All four environment files parse as valid YAML with the expected structure.
- Every pinned PyPI package in the pip sections resolves to a Python 3.11 wheel for Linux x86-64, Windows x86-64 and macOS arm64 (`pip download --only-binary=:all:` against PyPI). This revealed that the sentencepiece 0.2.1 wheel requires glibc ≥ 2.27; a workaround is documented.
- The PyTorch `+cpu` / `+cu126` wheels could not be fetched (the PyTorch index was also unreachable); the tags follow PyTorch's published naming for 2.8.0.
- `scripts/conda_setup.sh` was executed against a stand-in `conda` command that records calls and runs `conda run` with the real Python stack: environment creation, the update path on a second run, `doctor`, `pip freeze` and `conda env export` all ran, and an invalid profile is rejected. `start_web.sh` served the app through `conda run` (HTTP 200). All shell scripts pass `bash -n`. PowerShell scripts were not executed.
- The desktop app's conda discovery was unit-tested: it finds `~/miniforge3/envs/bnqa`, respects `BNQA_CONDA_ENV` and `BNQA_PYTHON`, and falls back to `python3`.
- The full test suite was re-run on this codebase (see `test-output.txt`).

First real-machine check: `bash scripts/conda_setup.sh cuda` (or `cpu`/`macos`), then the acceptance checklist below.

### Bugs found by execution and fixed in 1.1

- Every interactive question spawned a new process and reloaded the model (now a warm worker).
- Benchmarks reloaded the model for each of the four modes (now once per model).
- CLI mixed progress text into its JSON stdout; `train_all` children leaked output the same way.
- Intermediate checkpoints with optimizer state were never deleted.
- Takeaways named a "highest" combination when every score was tied at zero; heatmap colouring implied a winner on ties.
- Deprecated `torch_dtype` argument; unpinned `electron: latest`.

### Not executed

- Downloading, training or evaluating the real checkpoints; Gemma licence flow.
- CUDA, bitsandbytes 4-bit/QLoRA, BF16/FP16 mixed precision (the sandbox had no GPU).
- Hybrid retrieval with multilingual-e5 (model download blocked).
- Windows and macOS runtime; `npm run dist` installers; running the notebook on Colab/Kaggle.
- Your actual dataset (the package contains only an illustrative 30-row sample).

### Acceptance checklist on your machine

1. Create the environment with `scripts/conda_setup.sh` (or `.ps1`), `conda activate bnqa`, then `python -m bnqa.cli doctor` (check `conda_env`, `cuda_available`, GPU list) and the test suite.
2. Import your real file; check the audit (split sizes, groups, rejected rows, warnings).
3. Ask Qwen3 0.6B in raw mode; train it for 1 epoch; ask again in both fine-tuned modes.
4. Train all five (on a T4, Gemma may need a BF16 GPU); read each run's takeaways.
5. Benchmark with a small limit, read the predictions, then run all test questions.
6. Launch the desktop app on your OS (`bash scripts/start_desktop.sh`, or `npm run smoke` then `npm start` with the environment active).
