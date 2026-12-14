# Autodescripciones y estilo: contrastes CPU ya previstos

Se adelantan métodos existentes con matrices C0 verificadas, mientras termina
la generación BFI-2. Ninguna arquitectura ni extractor nuevos; todos los
modelos, controles y complementariedades se mantienen independientemente
de su RMSE. No es P04 completo ni validación psicológica de los patrones.

```autonomy
{
  "enabled": true,
  "max_seconds": 86400,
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
    "experiments/research/jobs/fixed_fusion.py",
    "experiments/research/jobs/mbti.py",
    "experiments/research/jobs/autodesc.py"
  ],
  "tasks": [
    {
      "id": "independent-autodesc-style",
      "criterion": "All nineteen existing planned autodescription/style predictive procedures: baseline; log-counts, presence and rates of fifteen frozen Alejandro-derived groups plus volume control (Ridge/CatBoost configurations selected only internally), existing fixed style HistGradientBoosting and style RBF kernel grid; each individual and both separately fixed global/trait original-ensemble complements. Keep all models/negative results, never prune by individual RMSE. Five original outer folds and three inner folds, original author rows/masks including valid zero labels; train-only transforms, RBF distance median, full tuned-branch crossfit for fusion weights. No external OOF configuration, mode or weight optimization and no independent best-OOF claim. Reuse existing verified C0 matrices and exact-context completed base fits, private write namespaces, block kernel and multi-alpha sharing. No LLM dependency or auxiliary MBTI targets in this subset; original audits, auxiliary and selected/matched text experiments and full P04 integration remain planned. Predictive exploration is not semantic/psychometric validation or full-phase completion. Existing supervisor and cumulative measured resources only, no purchases, test labels or human intervention.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.autodesc",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.autodesc",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "autodesc.json",
      "timeout": 72000,
      "attempts": 1
    }
  ]
}
```
