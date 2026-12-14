# Auditoría automática autorizada v3

Contrato nuevo; conserva los recibos históricos y los presupuestos.

```autonomy
{
  "enabled": true,
  "max_seconds": 10800,
  "max_codex_calls": 4,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "0",
    "TRANSFORMERS_OFFLINE": "0",
    "HF_HUB_DISABLE_TELEMETRY": "1"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/audits.py",
    "experiments/research/protocol.py",
    "experiments/research/generation.py",
    "experiments/research/questionnaires.py",
    "experiments/research/structured.py",
    "experiments/research/verify.py",
    "experiments/research/corpus_variant.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "docs/autonomy/research/AUDIT_POLICY.md",
    "experiments/results/research_bigfive_v1/preparation/corpus_review/samples.csv",
    "experiments/results/research_bigfive_v1/preparation/corpus_review/manifest.json"
  ],
  "tasks": [
    {
      "id": "corpus-llm-audit",
      "criterion": "All original 376 train samples reviewed by two distinct pinned local LLMs in isolated contexts, no targets or other-review visibility. Real token-decoder callbacks and parsed outputs verified against all 752 annotations. Report agreement, kappa, disagreements, uncertainty and exact hashes. These are exploratory automated audits, not human validation. Quality failure blocks only C1 according to fixed C0 fallback, not a human adjudication dependency. Global and original P08 inference budgets remain cumulative. No scientific regression result claimed.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.audits",
        "corpus",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.audits",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "audit.json",
      "timeout": 9600,
      "attempts": 1
    }
  ]
}
```
