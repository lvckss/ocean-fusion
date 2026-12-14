# Controles semánticos: comprobación de crossfit y consumo existentes

El entrenamiento y verificador V5 terminaron con código0. Se conserva el
veto por falta de evidencia explícita en el JSON. Se verifican las40
fusiones frente a sus ramas ajustadas y cachés reales, sin entrenar nuevos
regresores. Se guardan snapshots reales de los cargos globales y P05 antes
y después de la certificación. Los13 procedimientos no cambian.

```autonomy
{
  "enabled": true,
  "max_seconds": 4500,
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
    "experiments/research/jobs/semantic_means.py",
    "experiments/research/jobs/semantic_means_certificate.py",
    "experiments/results/research_bigfive_v1/semantic_mean_ridge_cpu_v5/semantic_means.json",
    "experiments/results/research_bigfive_v1/semantic_mean_ridge_cpu_v5/attempts/independent-semantic-means-01/analysis.json"
  ],
  "tasks": [
    {
      "id": "independent-semantic-means",
      "criterion": "All thirteen existing semantic mean-Ridge controls: original ensemble; big5_mpnet,mpnet,luar,qwen3 mean_ridge individually and both separate fixed global/trait original-base additions. Preserve original semantic_fold, seven ridge alphas, original train-only author-balanced post component moments normalization, five external and three internal folds, original author rows/masks/6404 observed targets and valid zero labels. CPU-only existing NumPy/SciPy ridge path; charge actual CPU and never start CUDA or allocate GPU. Complete tuned-branch crossfit to fit fusion weights within training; no OOF-external optimization, pruning by individual RMSE or final winner promotion. Actual verifier must export13 required case count, every prediction/fit-receipt hash and originalfold/mask/target hash checks and allfour moment sources. Reuse original embeddings, existing moments and completed native Ridge models only if exact source/code/fitIDs/alphas/training-target hash/normalizer scope match; private output namespaces, original data/models untouched. No new encoder/architecture, LLM or supervisor. Retain all negative individual and complement results. This independent CPU block is not the full P05 neural/architecture selector or hybrid consolidation. Real accumulated global/P05 budgets and no economic spending, test labels or human intervention. Posthoc actual verification of the already completed13 procedures; original run/verifier exited0 but native reviewer correctly requested explicit complete-branch crossfit and CPU-ledger evidence. Preserve original veto and all exact predictions/fit receipts. No new regressor training allowed: a raising budget rejects any attempted fit. Reconstruct actual calibration rows for every one of40 outer fusions from cached complete tuned branches, verify all three original meta splits and exact design equality, then recompute weights from outer-training labels only and reproduce saved outer predictions exactly. Export all40 checks and240 complete branch prediction checks. Snapshot the real usage ledger BEFORE any certification charge and afterwards, including positive original accumulated P05 and global CPU/wall charges and unchanged created; source Budget atomically charges both. Do not equate an assertion or exit0 with this actual verification. No changed protocol or model, no metric-dependent configuration and no review labelled human.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.semantic_means_certificate",
        "--output",
        "{run}",
        "--source",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1/semantic_mean_ridge_cpu_v5"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.semantic_means",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "semantic_means.json",
      "timeout": 3600,
      "attempts": 1
    }
  ]
}
```
