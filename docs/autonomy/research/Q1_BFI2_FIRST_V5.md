# Primera comparación predictiva Q1: BFI-2

Contrato preparado; se inicia cuando estén aceptadas las respuestas de los1611
autores. No se reduce cobertura para adelantar una métrica. Los44 candidatos
son el subconjunto BFI-2 exacto del plan original de77, sin selección por OOF.
Se completan Ridge, CatBoost y complementariedades antes de implementar ROME.
Las otras dos familias de cuestionarios y la auditoría psicológica siguen
pendientes y no se declaran realizadas con este contraste.

Presupuesto inicial:12 h CPU-job y24 h pared, dentro del consumo P09 acumulado.
Revisable por consumo real sin modificar el evaluador. No compras ni APIs de pago.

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
    "experiments/research/jobs/q1_bfi2.py",
    "experiments/research/jobs/tests/test_q1_bfi2.py",
    "experiments/research/inference/teacher.py",
    "experiments/research/contexts.py",
    "experiments/research/structured.py"
  ],
  "tasks": [
    {
      "id": "q1-bfi2-first",
      "criterion": "Complete real five-outer/three-inner-fold Ridge/CatBoost comparisons for the full original author roster, with all44 preregistered BFI2 raw/aggregate, regularization/depth and matched +LUAR configurations; four family procedures, all44 inner-only selector and coverage+volume control. All six procedures evaluated individually and as additions to original ensemble, both separately fixed global and trait fusion, nineteen total procedures. Fusion weights trained from fully tuned branch crossfit confined to training. Preserve original author/fold/label-mask hashes, zero targets and train-only transformations; no external OOF configuration/weight selection or independent best-OOF claim. Only exact teacher responses with complete1611-author coverage and accepted chunk receipts/signatures; local frozen teacher receives no targets, validation or test labels; no legacy response aliases or missing-author substitutions. Cache point models across selectors only with exact training-target/mask/features/IDs/seed/source keys. Preserve negatives and all complements. Explicitly exploratory synthetic response features, not psychometric validation; full remaining ROME-MBTI/IPIP inventories remain planned and this is not full P09 completion. Existing supervisor and measured cumulative resources; no economic spending. Neural implementation allowed only after this real comparison is supervisor-accepted.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.q1_bfi2",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.q1_bfi2",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "q1_bfi2.json",
      "timeout": 85000,
      "attempts": 1
    }
  ]
}
```
