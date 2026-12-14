# Corrección del binding de la plantilla preregistrada

El primer adaptador omitió el ejemplo JSON ya fijado en PROMPTS.md.
Se ha corregido el código para usar literalmente ese documento, sin cambiarlo.
El modelo, escalas, límite 1024, único retry y presupuesto global siguen iguales.
El contrato anterior permanece bloqueado con sus fuentes y fallos conservados.
No se han observado scores externos ni usado autores reales.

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
    "tests/test_research_questionnaires.py",
    "tests/test_prompt_binding.py",
    "data/models/research/qwen3_1_7b/source.json"
  ],
  "tasks": [
    {
      "id": "smoke-corrected",
      "criterion": "Correct the implementation to use the exact preregistered prompt, including its JSON example. Same model, token cap, greedy decoding and accumulated budgets. Synthetic only, no research phase accepted. Failed earlier run remains preserved. Stop on another schema failure.",
      "command": [
        "{python}",
        "-c",
        "from pathlib import Path; import sys; from experiments.research.assets import verify,smoke; verify(Path(\"experiments/results/research_bigfive_v1/assets\"),\"download\"); smoke(Path(sys.argv[1]))",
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
