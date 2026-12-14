# Inferencia con gramática incremental equivalente

Se mantiene el primer benchmark y su veto por detalle insuficiente del
recibo. El ejecutor incremental evita volver a analizar todo el prefijo
en cada token, conservando el mismo lenguaje y las mismas decisiones LLM.

```autonomy
{
  "enabled": true,
  "max_seconds": 1200,
  "max_codex_calls": 2,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/inference/benchmark.py",
    "experiments/research/generation.py",
    "experiments/research/structured.py",
    "experiments/research/questionnaires.py",
    "experiments/research/protocol.py",
    "experiments/research/diagnostics/questionnaire_pilot.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "data/models/research/qwen3_1_7b/source.json",
    "experiments/results/research_bigfive_v1/questionnaire_resource_pilot_v3_corrected/pilot.json",
    "experiments/results/research_bigfive_v1/questionnaire_resource_pilot_v3_corrected/calls.json",
    "experiments/results/research_bigfive_v1/questionnaire_resource_pilot_v3_corrected/contexts.json",
    "experiments/research/inference/automaton.py",
    "experiments/research/inference/test_automaton.py",
    "experiments/research/inference/benchmark_incremental.py"
  ],
  "tasks": [
    {
      "id": "inference-cost",
      "criterion": "Bounded real GPU inference cost experiment only, using the same four preregistered train-author BFI2 prompts, pinned Qwen3-1.7B checkpoint, literal prompts/scales/support grammar, greedy decoding and max4096 input/1024 output. Compare left-padded SDPA batches1/2/4 with memoized literal tokenization; retain every trial, skipped memory-bound sizes and paired answer/support equality against existing eager pilot. Select hardware execution only by observed cost/memory, never personality targets or predictive RMSE. Four strict parsed outputs per completed trial, positive callbacks, measured synchronized wall time and actual peak GPU reservation <=min10GiB/85%. Report bounded scope; no universal bitwise equivalence or Q1/psychological acceptance. No labels/test authors/new post embeddings/new model training. CPU-only scientific core runs independently; a deferred costly inference branch does not stop it. Incremental executor must preserve the identical literal-token grammar (all allowed tokens checked on9 full paths with values/nulls/support choices and prefix reset). Report actual per-output input lengths, synchronization before/after, memoization, GPU total bytes,85% and10GiB so the cap is independently computable from inline JSON. Backend batching may change numerical outputs; retain paired equality and do not claim cross-backend cache compatibility where outputs differ. This is inference optimization, not new supervisory infrastructure.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.inference.benchmark_incremental",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-c",
        "import json,sys; from pathlib import Path; v=json.loads((Path(sys.argv[1])/\"benchmark.json\").read_text()); assert v[\"complete\"] and not v[\"target_labels_read\"] and not v[\"test_authors_used\"]; t=[t for t in v[\"trials\"] if \"skipped\" not in t]; assert t and all(x[\"authors\"]==4 and x[\"peak_vram_bytes\"]<=x[\"vram_cap_bytes\"] for x in t); assert all(r[\"strict_parser_passed\"] and r[\"grammar_callbacks\"]>0 and r[\"output_tokens\"]<=1024 for x in t for r in x[\"per_output\"]); print(\"Actual paired inference timing/memory and strict outputs verified; no scientific Q1 acceptance\")",
        "{run}"
      ],
      "evidence": "benchmark.json",
      "timeout": 900,
      "attempts": 1
    }
  ]
}
```
