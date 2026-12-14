# Evidencia completa del smoke estructurado

La versión previa produjo JSON válido pero Codex vetó la aceptación por recibo
insuficiente. Se preserva ese veto y se añaden trazas reales de callbacks y
controles negativos independientes, hashes de código/prompts/modelo y saldo
global. El supervisor y sus criterios de evaluación no se relajan.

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
    "data/models/research/qwen3_1_7b/source.json",
    "docs/autonomy/research/DECODING.md",
    "tests/test_structured_questionnaires.py"
  ],
  "tasks": [
    {
      "id": "structured-proof",
      "criterion": "Accept only synthetic technical evidence: actual positive grammar callback count proves token restrictions were active before generation; strict parser rejects corrupted IDs; exact model revision and literal prompt hashes match; all three arrays have 60 entries; same greedy settings, 1024-token cap and cumulative global budget. No psychological-quality or research-completion claim. Stop on inconsistent proof.",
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
