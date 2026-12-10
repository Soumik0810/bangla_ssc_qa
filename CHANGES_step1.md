# Step 1 changes (thesis plan, Nov 7)

1. **Repetition penalty.** `Engine.generate(..., repetition_penalty=1.0)` passes it to `model.generate` when it is not 1.0. The benchmark/ask workflow default is 1.1. New field "Repetition penalty" in the Ask settings (shared by Benchmark). It is stored in each report's config and in every prediction's output (`repetition_penalty`).
2. **Prompt version 3** (`PROMPT_VERSION = 3`). The old v2 prompt told every model it was a mathematics tutor and to end with `<final>`, which is wrong for Physics, Chemistry and Biology. v3 is subject-neutral: steps plus `<final>` for calculations, connected sentences and no `<final>` for explanations. Adapters trained with v1/v2 still use their own version. Raw and new fine-tuned runs use v3.
3. **Qwen3 thinking** was already off (`enable_thinking=False` in `_template`). No change needed.
4. Tests: fake engine accepts the new argument; `test_models.py` expects prompt version 3; two new tests in `tests/test_v12.py`.

Old reports (prompt v2, no repetition penalty) are not comparable with new runs. Re-run raw and fine-tuned modes.
