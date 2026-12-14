# BFI2 por lotes — variante de payload compacto

Decisión autónoma, basada en coste y contenido del prompt, sin observar
métricas de un modelo entrenado con estas respuestas. Se envían IDs/texto;
hashes y offsets completos se conservan/verifican fuera del LLM. No se
mezclan cachés de prompts o backends diferentes. El primer chunk es un
checkpoint de ejecución; la cobertura científica sigue siendo todos los
autores y los mismos cinco folds/máscaras en la regresión posterior.

```autonomy
{
  "enabled": true,
  "max_seconds": 1800,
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
    "experiments/research/inference/teacher.py",
    "experiments/research/generation.py",
    "experiments/research/structured.py",
    "experiments/research/contexts.py",
    "experiments/research/selection.py",
    "experiments/research/questionnaires.py",
    "experiments/research/protocol.py",
    "experiments/research/diagnostics/questionnaire_pilot.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "data/models/research/qwen3_1_7b/source.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/inputs/authors.csv",
    "experiments/results/research_bigfive_v1/inputs/*-60.json",
    "experiments/results/research_bigfive_v1/inputs/ipip50.json"
  ],
  "tasks": [
    {
      "id": "teacher-bfi2-chunk",
      "criterion": "Compute one resumable chunk of at most8 fixed SDPA batches of4 authors for BFI2, not a coverage reduction: total required remains1611. Exact pinned model/items/instructions; explicitly different lean payload containing only post IDs/text while full source-body hashes/offsets remain in cache and are checked locally against original bodies and author IDs. Shared contexts across all3 inventory definitions, <=2048 body tokens and <=4096 total prompt, <=1024 output, strict60-item response parser and positive per-output grammar callbacks. No target label reader, test labels or supervised fitting; no Q1 or psychological acceptance claimed. Include per-output cache/prompt/context hashes, verified fragment records and synchronized batch durations/peak memory <=min10GiB/85% actual GPU. Cached responses must match the complete backend/group/prompt/model signature; no legacy eager cache aliases. Accept honest completed chunk only, with dataset_complete false until all1611 generated. CPU scientific experiments continue independently. No economic spending or new supervision infrastructure.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.inference.teacher",
        "run",
        "--output",
        "{run}",
        "--batches",
        "8"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.inference.teacher",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "teacher_chunk.json",
      "timeout": 1500,
      "attempts": 1
    }
  ]
}
```
