# P04: recuento real y confianza de los votos existentes

La revisión nativa rechazó el resumen anterior por omitir los recuentos efectivos y la distribución de confianza. Se conservan el rechazo y las300 respuestas. No se repite inferencia ni se cambia el umbral original; el resultado no certifica respaldo psicológico.

```autonomy
{
  "enabled": true,
  "max_seconds": 3600,
  "max_codex_calls": 2,
  "codex_timeout": 600,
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
    "experiments/results/research_bigfive_v1/inputs/ipip50.json",
    "experiments/research/inference/teacher_roster.py",
    "experiments/research/jobs/q1_bfi2.py",
    "bigfive/post_embeddings.py",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/change.json",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json",
    "experiments/research/audits.py",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/samples.csv",
    "docs/autonomy/research/revisions/20261212_recovery/P04_exact_integration_v6/audit_sample_preparation.json",
    "data/models/research/qwen25_1_5b/source.json",
    "docs/autonomy/research/AUDIT_POLICY.md",
    "experiments/research/jobs/autodesc_audit_summary.py",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/audit.json",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/annotations.csv",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/samples.csv",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/qwen3-a/*.json",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/qwen25-b/*.json",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/manifest.json"
  ],
  "tasks": [
    {
      "id": "p04-autodescription-summary",
      "criterion": "Verify and expose all actual original 300 blinded model votes on the same150 training samples, exactly150 per pinned reviewer, their confidence/supported/uncertain counts,124 agreements,26 disagreements,134 doubtful and16 favorable consensus. Existing audit verifier checks every original source/body/proposal/prompt/model/output/callback hash. Preserve original threshold0.0 strictly as descriptive audit completion; it certifies no psychological validity. Confidence is model self-report, not calibrated/human validation. Keep original failed native report and all raw votes unchanged; regenerate zero reviews, models or predictions. No human, target labels, test text or other-review visibility. Existing supervisor and cumulative CPU P08 resources. This is completion of the already required evidence summary, not a new scientific gate or P04 predictive completion. All downstream individual/complementarity comparisons remain required.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.autodesc_audit_summary",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.autodesc_audit_summary",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "audit_summary.json",
      "timeout": 1200,
      "attempts": 1
    }
  ]
}
```
