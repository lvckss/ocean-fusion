# Preparación técnica autorizada — 10/12/2026

Contrato limitado al inventario real, pruebas y generación de lotes de revisión.
No completa P01 ni el contrato A. No entrena predictores, no genera respuestas LLM
y no elimina las dependencias humanas del plan. Usa el supervisor existente.
Su consumo cuenta contra las cotas globales del estudio.

```autonomy
{
  "enabled": true,
  "max_seconds": 10800,
  "max_codex_calls": 12,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4"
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
    "uv.lock"
  ],
  "tasks": [
    {
      "id": "inventory",
      "criterion": "Technical preparation only: complete real embedding integrity, original folds/masks and reconstructed local ensemble calibration; no research fits or external scores. Missing later bindings remain pending.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.readiness",
        "inventory",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.readiness",
        "verify",
        "--name",
        "inventory",
        "--output",
        "{run}"
      ],
      "evidence": "inventory.json",
      "timeout": 3600,
      "attempts": 1
    },
    {
      "id": "guards",
      "criterion": "Synthetic isolation/checkpoint/supervisor tests pass; no claim that unimplemented methods are ready.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.readiness",
        "guards",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.readiness",
        "verify",
        "--name",
        "guards",
        "--output",
        "{run}"
      ],
      "evidence": "guards.json",
      "timeout": 600,
      "attempts": 1
    },
    {
      "id": "review",
      "criterion": "Blinded train-only corpus review batch exists and is signed. Human review must remain incomplete; P01 and full A must remain unaccepted. This task prepares evidence, not research completion.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.readiness",
        "review",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.readiness",
        "verify",
        "--name",
        "review",
        "--output",
        "{run}"
      ],
      "evidence": "review_batch.json",
      "timeout": 1200,
      "attempts": 1
    }
  ]
}
```
