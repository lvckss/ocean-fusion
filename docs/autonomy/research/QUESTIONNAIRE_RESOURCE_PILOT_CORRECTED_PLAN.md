# Piloto técnico Q1 con recuento real de tokens

Contrato nuevo tras el fallo técnico de BatchEncoding. Se preserva el primer
veto y sus fuentes. Dos pruebas verifican el límite, incluida la igualdad con
la longitud tensorial real del generador en los tres inventarios y el retry.
Mismos modelo, prompts, inventarios, límites y presupuestos; cero entrenamientos.
El contrato científico principal continúa detenido por su límite de ajustes.

```autonomy
{
  "enabled": true,
  "max_seconds": 7200,
  "max_codex_calls": 2,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/diagnostics/*.py",
    "experiments/research/generation.py",
    "experiments/research/questionnaires.py",
    "experiments/research/structured.py",
    "experiments/research/selection.py",
    "experiments/research/contexts.py",
    "experiments/research/protocol.py",
    "experiments/research/verify.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "experiments/results/research_bigfive_v1/inputs/*-60.json",
    "experiments/results/research_bigfive_v1/inputs/ipip50.json",
    "data/models/research/qwen3_1_7b/source.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/inputs/authors.csv",
    "data/features_v3/post_embeddings/mpnet/manifest.json",
    "tests/test_context_budget.py",
    "docs/autonomy/research/revisions/20261210_llm_audit_v3/token_packing_fix.json"
  ],
  "tasks": [
    {
      "id": "questionnaire-resource-pilot",
      "criterion": "Technical preparation only: exactly 32 preregistered training authors, three official inventories and 96 real cached generations. No target-label file reader, test authors, regressors, MoE or phase Q1 acceptance. Verify exact post bodies/offsets and author scope, identical fragments across inventories, pinned model and literal prompts, positive real grammar callbacks for all outputs, strict answer parser, <=2048 post tokens, <=4096 total prompt tokens and <=1024 output tokens per call with at most one format retry. Preserve fit-budget halt; a successful pilot cannot authorize numerical training or waive complete-pipeline promotion crossfit. Report actual/prospective token and GPU cost under unchanged cumulative P07/P09/global budgets. Do not present coverage or schema as psychological quality.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.diagnostics.questionnaire_pilot",
        "pilot",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.diagnostics.questionnaire_pilot",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "verification.json",
      "timeout": 5400,
      "attempts": 1
    }
  ]
}
```
