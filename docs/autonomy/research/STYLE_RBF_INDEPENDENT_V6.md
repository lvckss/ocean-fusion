# Contraste P04 de estilo RBF ya preregistrado

Se ejecuta en CPU mientras continúa Q1 y la inferencia LLM. Misma rejilla
original de14 opciones; ningún cambio en selección, folds o máscaras.
Cuatro procedimientos con evaluación individual y complementariedad.
Este contraste no sustituye la integración y auditoría de P04.

```autonomy
{
  "enabled": true,
  "max_seconds": 72000,
  "max_codex_calls": 2,
  "codex_timeout": 600,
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
    "experiments/research/structured.py",
    "experiments/research/jobs/verify_fusion.py",
    "experiments/research/diagnostics/test_fixed_fusion_proof.py",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/change.json",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json",
    "experiments/research/jobs/style_rbf.py",
    "experiments/research/jobs/retrieval.py",
    "experiments/research/jobs/verify_fusion.py",
    "experiments/research/jobs/fixed_fusion.py"
  ],
  "tasks": [
    {
      "id": "independent-style-rbf",
      "criterion": "Run the existing preregistered P04 style-RBF method now on spare CPU, independently of expensive LLM generation. Exactly14 original combinations of7Ridgealphas and2RBFgammas, only originalC0 style features. Four complete procedures: originalensemble, selectedstyleRBF alone, and separatelyfixedglobal/trait ensemble complements. Five originalouterfolds,3innerfolds, exactauthor/targetmasks andzero valid. Scaling,RBFmedianbandwidth,alpha/gamma andweights learned only in correspondingtrain. Weights from complete tunedbranchcrossfit, never optimize on externalOOF. Retain all negatives, no individualRMSE pruning. Use private write namespaces and only exactcompatible completed kernel/base artifacts. No source-quality-excluded MBTI, LLM, newencoders orlabels:test. Actual verifier checks4procedures/20outerfolds and10realouterfusion designs/60completebranchcrossfits, reproducingexact savedouterpredictions with traininglabels only andNoNewFits; exportactualoutcomes, allhashes andfull before/after sharedglobal/P04resource snapshots. SharedP04 includes otherconcurrentP04preparations andglobalincludesQ1/P03/teacher: neverclaimisolated cost orzero originaltrainingfits. Source/featurehashes checked, actualCPU andnoCUDA. Existing supervisor, localcost0, unchangedscientificprotocol/budgets. This independentcontrast is not fullP04 orsemanticqualityacceptance; all remainingaudit/hybrid/ROME/final phases remainrequired. Same method/grid planned before observingexternal scores, no adaptivehyperparameter choices orwinner claim.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.style_rbf",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.style_rbf",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "style_rbf.json",
      "timeout": 70000,
      "attempts": 1
    }
  ]
}
```
