# Preparación de activos y comprobación sintética autorizadas

Usa el supervisor existente. No evalúa autores del corpus ni inicia P09a.
Consumo acumulado contra el presupuesto del estudio; sin aprobación científica por calidad.

```autonomy
{
  "enabled": true,
  "max_seconds": 10800,
  "max_codex_calls": 8,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "0",
    "TRANSFORMERS_OFFLINE": "0",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/*.py",
    "experiments/semantic_mil/*.py",
    "experiments/semantic_mil/protocol.json",
    "experiments/joint_fusion/*.py",
    "bigfive/*.py",
    "tests/test_research.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "data/authors_train.csv",
    "data/authors_test.csv",
    "data/features_v3/tfidf_full/folds.csv",
    "data/features_v3/tfidf_full/target_mask_train.npy",
    "pyproject.toml",
    "uv.lock",
    "experiments/results/research_bigfive_v1/inputs/*-60.json",
    "experiments/results/research_bigfive_v1/inputs/ipip50.json",
    "docs/audits/rome_20261209.json",
    "tests/test_research_questionnaires.py"
  ],
  "tasks": [
    {
      "id": "download",
      "criterion": "Pinned local generator weights and tokenizer hashes verified; no encoders or corpus inference.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.assets",
        "download",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.assets",
        "verify",
        "--name",
        "download",
        "--output",
        "{run}"
      ],
      "evidence": "download.json",
      "timeout": 3600,
      "attempts": 1
    },
    {
      "id": "smoke",
      "criterion": "Synthetic 60-item BFI2 response passes schema using GPU within global token/memory budgets. This does not certify psychological quality or accept a research phase. Failure must stop, no model/prompt substitution.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.assets",
        "smoke",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.assets",
        "verify",
        "--name",
        "smoke",
        "--output",
        "{run}"
      ],
      "evidence": "smoke.json",
      "timeout": 600,
      "attempts": 1
    }
  ]
}
```
