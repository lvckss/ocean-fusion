# Textos autodescriptivos y control de longitud: contraste previsto

Se completa el contraste pendiente de P04 sin esperar a la generación LLM.
Se evalúan ambas vistas por separado y con el ensemble, en los dos modos
de fusión ya previstos. La selección es la del pipeline original, sin etiquetas.
No se cambia el supervisor ni se declara completado P04.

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
    "experiments/research/jobs/autodesc_text.py"
  ],
  "tasks": [
    {
      "id": "independent-autodesc-text",
      "criterion": "All seven existing preregistered P04 text contrasts: original ensemble; autodescriptive SELF_SELECT documents and deterministic length-matched control individually; both separate fixed global/trait original-base additions for each. Reuse original Study.autodescription_documents without labels or OOF-dependent selection. Retain all negatives, including overlap when insufficient alternative posts, and all author rows. Original 5 external and 3 internal folds, original masks and zeros. Fit vocabulary/IDF and alpha in training context only; complete tuned-branch crossfit to fit fusion weights; no external OOF optimization or final winner promotion. Actual verifier must recompute original folds/masks/labels and all seven prediction/receipt hashes, original document/source hashes, and both 1611-author views, then export actual verification_summary into JSON. Semantic audit and auxiliary MBTI remain separate; this is exploratory predictive comparison, not psychological validation or complete P04/hybrid. CPU only, four threads, no LLM/embedding regeneration/test labels/purchases/human dependency; existing supervisor with accumulated real budgets. Private write caches and immutable exact-key reuse only.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.autodesc_text",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.autodesc_text",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "autodesc_text.json",
      "timeout": 64800,
      "attempts": 1
    }
  ]
}
```
