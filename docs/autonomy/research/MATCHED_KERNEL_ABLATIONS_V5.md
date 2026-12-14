# Ablaciones completas de bloques, ya previstas

Se retiran sistemáticamente palabras, caracteres, estilo y MBTI, conservando
todos los contrastes individuales y con el ensemble. Ninguna retirada se
elige tras observar OOF. Mismos métodos y grids del plan; CPU independiente
de la auditoría/generación GPU. No se declara P03 híbrido completado.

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
    "experiments/research/jobs/kernels.py",
    "experiments/research/jobs/kernel_ablations.py",
    "experiments/research/jobs/retrieval.py",
    "experiments/results/research_bigfive_v1/matched_kernel_late_v5/kernels.json"
  ],
  "tasks": [
    {
      "id": "matched-kernel-ablations",
      "criterion": "All37 existing matched block-ablation procedures: baseline; remove each of words/chars/style/M4 MBTI in turn; joint F1/F2 internal kernel selector and separately fixed global/trait Late Fusion per removal (12 components), every component individually and both fixed original-base complements (24). Full-model reference already accepted matched_kernel_late_v5. Never choose a removal or mode from external OOF scores, never drop negatives. Five original outer folds and three inner folds, original labels/masks/zeros; fit-local vocabulary/IDF/scalers/kernel trace/RBF distance/regularization and complete tuned-branch crossfit to fit fusion weights. Original preregistered grids and M4; no new model architecture. Reuse exact compatible primitive/base caches in private write namespaces; no new embeddings or LLM, source/data hashes preserved. Actual verifier must export all37 case counts, output/receipt hash checks and original fold/mask checks into JSON, not only exit0. Exploratory ablations do not claim independent best-OOF selection or full P03/hybrid completion. Original supervisor and accumulated real budgets, no purchases/test labels/human dependency.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.kernel_ablations",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.kernel_ablations",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "ablations.json",
      "timeout": 72000,
      "attempts": 1
    }
  ]
}
```
