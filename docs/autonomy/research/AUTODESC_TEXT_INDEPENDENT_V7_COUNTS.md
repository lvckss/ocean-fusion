# Textos autodescriptivos: conteos reutilizados con orden CSR exacto

Se conservan los siete procedimientos y la selección de textos del V6.
Se reutilizan conteos sin filtrar y primeras posiciones por documento,
reaprendiendo DF/vocabulario/IDF solo con train. El orden CSR del train
se reconstruye exactamente para conservar los kernels float32 originales.
Se requieren los cuatro contrastes completos de equivalencia antes del
arranque; el ensayo ingenuo incompatible queda conservado como negativo.
El supervisor, los cinco folds, las máscaras y las tres particiones
internas permanecen intactos. Se verifica la ascendencia real de las20
fusiones sin nuevos ajustes de regresores durante esa comprobación.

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
    "experiments/research/jobs/autodesc_text.py",
    "experiments/research/jobs/autodesc_text_exact.py",
    "experiments/research/jobs/text_controls.py",
    "experiments/research/jobs/count_documents.py",
    "experiments/research/jobs/autodesc_text_counts.py",
    "experiments/research/jobs/verify_fusion.py",
    "experiments/research/diagnostics/test_count_documents.py",
    "experiments/results/research_bigfive_v1/count_document_equivalence_v5.json",
    "experiments/results/research_bigfive_v1/autodesc_document_counts_v5/*/*/manifest.json",
    "experiments/scripts/baselines/lexical.py"
  ],
  "tasks": [
    {
      "id": "independent-autodesc-text",
      "criterion": "All seven existing preregistered P04 text contrasts: original ensemble; autodescriptive SELF_SELECT documents and deterministic length-matched control individually; both separate fixed global/trait original-base additions for each. Reuse original Study.autodescription_documents without labels or OOF-dependent selection. Retain all negatives, including overlap when insufficient alternative posts, and all author rows. Original 5 external and 3 internal folds, original masks and zeros. Fit vocabulary/IDF and alpha in training context only; complete tuned-branch crossfit to fit fusion weights; no external OOF optimization or final winner promotion. Actual verifier must recompute original folds/masks/labels and all seven prediction/receipt hashes, original document/source hashes, and both 1611-author views, then export actual verification_summary into JSON. Semantic audit and auxiliary MBTI remain separate; this is exploratory predictive comparison, not psychological validation or complete P04/hybrid. CPU only, four threads, no LLM/embedding regeneration/test labels/purchases/human dependency; existing supervisor with accumulated real budgets. Private write caches and immutable exact-key reuse only. Exact stateless control acceleration: same absolute length/post-ID-SHA greedy choices, precomputed hashes and nearest length buckets; original nested models/grid/transformations unchanged.2000 synthetic and13 real author cases yielded identical original control indices; measured321x faster in those real cases, not a whole-study speedup claim. Bind both original and accelerated sources and document contents; charge CPU preparation in existing ledger. Previous slow preparation run stopped before any predictive reports and its526.224 seconds were charged and retained; no restart due observation timeout or OOF outcomes. Exact deterministic count reuse, without changing text selection, candidate grid or numerical outputs. Cached unfiltered counts and within-document first-occurrence positions must reproduce original fit-local vocabulary/IDF and reference training CSR discovery order; naive sorted counts were measured incompatible (float32 trainGram differences up to7.1e-5) and must never alias old kernels. The corrected adapter must have actual complete original outer-fold compatibility proof for allfour selected/matched word/char views, plus tests of the exact200000feature cap/frequency ties, arbitrary fit order, empty rows, heldout mutation and corrupted cache rejection. Require matching original document/helper/reference/kernel source and countmanifest/file hashes. Reuse old point/kernel artifacts only under these exact logical feature signatures, identical target/mask/IDs/seed/candidates and original private cache envelopes; no embedding regeneration. The actual verifier must reconstruct all20 outer fusions from120 cached complete tuned-branch crossfits, verify exact calibration/splits and saved outerpredictions with training-only recomputed weights, refusing any new regressor fit during verification. Export actual crossfit checks and positive cumulative P04/global resourceledger snapshots; global values include other concurrent phases and are not isolatedjob claims. Preserve old partial predictions/cachepoints, plan/source hashes and actual spent costs. Run only after old autodescCPUcommand actual terminal, not merely an observation timeout; do not modify active frozen source or evaluation protocol. Allseven model procedures, masks,5x3 folds and all negatives/complements remain required; no score-based pruning or finalwinner selection.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.autodesc_text_counts",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.autodesc_text_counts",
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
