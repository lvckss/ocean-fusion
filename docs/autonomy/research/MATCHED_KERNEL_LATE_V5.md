# Kernel Fusion y Late Fusion con información emparejada

Se adelantan los contrastes ya contemplados, utilizando M4 fijado antes
de observar resultados MBTI. Se conservan ambos modos de Late Fusion
y los dos de complementariedad; selección posterior solo dentro de train.
No se declara completado P03 ni validada la semántica de la extracción.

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
    "experiments/research/jobs/kernels.py"
  ],
  "tasks": [
    {
      "id": "matched-kernel-late",
      "criterion": "Sixteen matched-information predictive procedures: baseline; F1 linear kernels with36 configurations, F2 RBF-style kernels with72, F1/F2 inner-only selector, and two separately fixed global/trait late-fusion procedures. All use identical C0 words/chars/style/M4 information; fit all preprocessing, TFIDF, kernel trace, RBF distance median, branch choices, weights only within corresponding training scopes. Five original outer folds evaluate only internally selected procedure; three inner folds and fully tuned branch crossfit for every learned fusion. Evaluate each individual and both fixed original-ensemble complements, preserve all negatives. No external OOF mode/configuration/weight selection or independent best-OOF claim. Exploratory MBTI extraction, not psychological validation; full P03 ablations and original phase integration remain planned, no premature full-phase claim. Reuse completed immutable exact-context base caches with private write namespaces, share block Grams and multi-alpha solves within job. No new post embeddings, labels from test, purchases, human dependency or new supervisor; enforce existing integrity/leakage checks and record cumulative measured resources.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.kernels",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.kernels",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "kernels.json",
      "timeout": 72000,
      "attempts": 1
    }
  ]
}
```
