# Contrastes de fusión con modos fijados

Decisión metodológica autónoma por coste observado del selector adaptativo.
No se cambia ese experimento: se evalúan también los dos modos fijos ya
contemplados. No existe promoción interna sobre filas que ajustaron pesos,
porque no se realiza ninguna promoción ni selección de modo. Los pesos sí
se aprenden sobre predicciones crossfit de ramas entrenadas solo en train.
La comparación externa sigue siendo nested y descriptiva/exploratoria.

```autonomy
{
  "enabled": true,
  "max_seconds": 43200,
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
    "experiments/semantic_mil/*.py",
    "experiments/semantic_mil/protocol.json",
    "experiments/joint_fusion/*.py",
    "bigfive/*.py",
    "tests/*.py",
    "docs/autonomy/RESEARCH_PLAN.md",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "docs/autonomy/research/AUDIT_POLICY.md",
    "docs/autonomy/research/DECODING.md",
    "docs/autonomy/research/EXECUTION.md",
    "docs/autonomy/research/revisions/20261210_llm_audit_v3/change.json",
    "docs/audits/rome_20261209.json",
    "data/authors_train.csv",
    "data/authors_test.csv",
    "data/features_v3/tfidf_full/folds.csv",
    "data/features_v3/tfidf_full/target_mask_train.npy",
    "data/processed_v3/manifest.json",
    "data/features_v3/estilo/manifest.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/*/manifest.json",
    "data/models/research/*/source.json",
    "experiments/results/research_bigfive_v1/inputs/*-60.json",
    "experiments/results/research_bigfive_v1/inputs/ipip50.json",
    "experiments/results/research_bigfive_v1/corpus_audit_v3/audit.json",
    "experiments/results/research_bigfive_v1/corpus_audit_v3/annotations.csv",
    "experiments/results/research_bigfive_v1/corpus_audit_certificate_v3/audit_certificate.json",
    "pyproject.toml",
    "uv.lock",
    "docs/audits/alejandro_20261209.json",
    "experiments/results/research_bigfive_v1/inputs/alejandro_autodesc_source.py",
    "docs/autonomy/research/revisions/20261210_llm_audit_v3/flat_composition_correction.json",
    "experiments/research/__init__.py",
    "experiments/research/protocol.py",
    "experiments/research/tabular.py",
    "experiments/research/native.py",
    "experiments/research/composition.py",
    "experiments/research/pipeline.py",
    "experiments/research/verify.py",
    "experiments/research/features.py",
    "experiments/research/methods.py",
    "experiments/research/auxiliary.py",
    "experiments/research/selection.py",
    "experiments/research/questionnaires.py",
    "experiments/research/corpus_variant.py",
    "experiments/research/audits.py",
    "experiments/research/generation.py",
    "docs/autonomy/research/revisions/20261210_compute_budget_v4/change.json",
    "docs/autonomy/research/revisions/20261210_compute_budget_v4/before/experiments/research/tabular.py",
    "docs/autonomy/research/revisions/20261210_compute_budget_v4/cache_isolation_fix.json",
    "docs/autonomy/research/revisions/20261210_compute_budget_v4/entry_receipt_fields.json",
    "experiments/research/jobs/selection.py",
    "experiments/research/jobs/fixed_fusion.py"
  ],
  "tasks": [
    {
      "id": "fixed-late-pooling",
      "criterion": "Nine fixed-procedure nested comparisons: original baseline and S0-S3 additions each with fixed global/trait fusion. Each fully tuned branch is crossfitted within training to fit fusion weights; five original outer folds evaluate only that frozen procedure. No promotion or mode choice is measured on its weight-training rows: modes are separately fixed in advance and final consolidation selection remains inner-only. Preserve masks/zero labels/test protection, all negatives and all cases. These are exploratory fixed-model contrasts, not an externally selected winner; the original adaptive inclusion experiment remains running separately. Exact-key completed caches only, separate write namespaces prevent process races. Existing supervisor, no new human gate.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.fixed_fusion",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.fixed_fusion",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "fixed_fusion.json",
      "timeout": 28800,
      "attempts": 1
    }
  ]
}
```
