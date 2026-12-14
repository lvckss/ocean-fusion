# Q1 BFI2: verificar las60 fusiones contra sus ramas reales

V8 no se inició. Se conservan1288 autores,44 configuraciones y19
procedimientos. La verificación comprueba las60 fusiones con360 predicciones
de ramas ajustadas y recalcula sus pesos solo sobre train. Se prohíbe
entrenar regresores durante esa comprobación. Se guardan los cargos reales
compartidos globales/P09, incluyendo su contexto de concurrencia. No se
añade una condición científica ni cambia el procedimiento evaluado.


Revisión operativa:600s para la revisión nativa tras dos timeouts reales de180s.
Configuraciones, datos y validación científica intactos.

```autonomy
{
  "enabled": true,
  "max_seconds": 86400,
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
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json"
  ],
  "tasks": [
    {
      "id": "q1-bfi2-first",
      "criterion": "Complete real five-outer/three-inner-fold Ridge/CatBoost comparisons for every one of the1288 original TRAINING authors, with all44 preregistered BFI2 raw/aggregate, regularization/depth and matched +LUAR configurations; four family procedures, all44 inner-only selector and coverage+volume control. All six procedures evaluated individually and as additions to original ensemble, both separately fixed global and trait fusion, nineteen total procedures. Fusion weights trained from fully tuned branch crossfit confined to training. Preserve original author/fold/label-mask hashes, zero targets and train-only transformations; no external OOF configuration/weight selection or independent best-OOF claim. Only exact teacher responses with complete1288-training-author coverage and accepted chunk receipts/signatures; local frozen teacher receives no targets, validation or test labels; no legacy response aliases or missing-author substitutions. Cache point models across selectors only with exact training-target/mask/features/IDs/seed/source keys. Preserve negatives and all complements. Explicitly exploratory synthetic response features, not psychometric validation; full remaining ROME-MBTI/IPIP inventories remain planned and this is not full P09 completion. Existing supervisor and measured cumulative resources; no economic spending. Neural implementation allowed only after this real comparison is supervisor-accepted. CV uses all1288 original training authors and never needs test feature rows. Generation for all323 original test authors continues independently and remains required for later Q1 final prediction/full study completion; no scope reduction or full P09 completion claim. Do not fabricate rows for missing training authors. Training-only feature matrices and cached inputs bind only required author responses; later test-only generation must not invalidate or refit CV models. Genuine null questionnaire abstentions are valid existing missingness, distinct from an ungenerated author. All array transformations and selection remain fit-local; changing absent unused test features cannot change CV predictions. Fixed empty-author cache identity: each new empty record is bound to its author index; only unambiguous single-empty legacy batches may be read. Never accept a shared ambiguous legacy file, mismatched author metadata or duplicate effective authors. Source04 remains rejected until its502/503 collision is certified with real accepted producer05 replacements; preserve all failures and avoid blanket regeneration. Nullable60-entry schema unchanged. Numeric source revisions preserve exact small-pool baseline predictions and raw tabular Gram keys; larger pools bind solver source hashes. The existing numerical and teacher checks must export their actual results into actual_verification_summary:19 verified procedures,1288 author-bound accepted teacher files, original folds/masks/6404 observed targets and every prediction/receipt hash. Do not rely only on exit0. No new gate, methods or data requirements; this makes the existing verifier results visible to the native JSON-only reviewer. Export actual complete tuned-branch crossfit verification from cached branch results for all60 outerfusions (360 branch checks): allthree original training splits, exact equality to cached calibration designs, and exact saved outerprediction reproduction after recomputing weights from corresponding traininglabels only. A raising NoNewFits budget rejects any attempted new regressor training during verification. Keep original actual before/after shared global/P09 ledger snapshots, unchanged created/limits and explicit attribution warning that P09 may include concurrent label-free teacher CPU/GPU/tokens and global includes other phases. Never call shared cumulative usage isolatedQ1 cost or claim zero fits for the original training. These export and verify existing conditions; no changed methods, hyperparameters, scope or new human gates.",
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
