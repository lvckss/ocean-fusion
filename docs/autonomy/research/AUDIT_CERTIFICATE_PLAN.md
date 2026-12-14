# Certificado exhaustivo de auditoría LLM v3

Se conserva el veto anterior. No se repiten ni reparan respuestas.

```autonomy
{
  "enabled": true,
  "max_seconds": 600,
  "max_codex_calls": 2,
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
    "experiments/results/research_bigfive_v1/preparation/corpus_review/manifest.json",
    "experiments/research/audit_certificate.py",
    "experiments/results/research_bigfive_v1/corpus_audit_v3/audit.json",
    "experiments/results/research_bigfive_v1/corpus_audit_v3/annotations.csv"
  ],
  "tasks": [
    {
      "id": "corpus-llm-certificate",
      "criterion": "Exhaustively certify all 752 existing parsed LLM outputs against the original 376 samples, exact isolated prompts, two pinned models, actual per-output positive decoder callback traces and strict parser negative controls. Original veto and failed quality threshold stay visible. Zero regenerated reviews, human validation, target labels or test text. Verify exact response hashes and cumulative budgets. Accept the audit evidence, not C1 quality or a regression result.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.audit_certificate",
        "certify",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.audit_certificate",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "audit_certificate.json",
      "timeout": 300,
      "attempts": 1
    }
  ]
}
```
