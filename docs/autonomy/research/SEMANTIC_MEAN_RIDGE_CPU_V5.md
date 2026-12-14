# Controles semánticos Ridge existentes, CPU independiente

Se ejecutan las cuatro medias con el normalizador original por momentos de
posts, selección interna de alfa y ambos complementos fijos al ensemble.
Se reutiliza semantic_fold; Ridge ya es NumPy/SciPy CPU y no necesita cargar
un encoder ni inicializar CUDA. La contabilidad usa CPU real. Este bloque
no sustituye las arquitecturas neuronales ni la consolidación P05.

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
    "experiments/research/jobs/semantic_means.py"
  ],
  "tasks": [
    {
      "id": "independent-semantic-means",
      "criterion": "All thirteen existing semantic mean-Ridge controls: original ensemble; big5_mpnet,mpnet,luar,qwen3 mean_ridge individually and both separate fixed global/trait original-base additions. Preserve original semantic_fold, seven ridge alphas, original train-only author-balanced post component moments normalization, five external and three internal folds, original author rows/masks/6404 observed targets and valid zero labels. CPU-only existing NumPy/SciPy ridge path; charge actual CPU and never start CUDA or allocate GPU. Complete tuned-branch crossfit to fit fusion weights within training; no OOF-external optimization, pruning by individual RMSE or final winner promotion. Actual verifier must export13 required case count, every prediction/fit-receipt hash and originalfold/mask/target hash checks and allfour moment sources. Reuse original embeddings, existing moments and completed native Ridge models only if exact source/code/fitIDs/alphas/training-target hash/normalizer scope match; private output namespaces, original data/models untouched. No new encoder/architecture, LLM or supervisor. Retain all negative individual and complement results. This independent CPU block is not the full P05 neural/architecture selector or hybrid consolidation. Real accumulated global/P05 budgets and no economic spending, test labels or human intervention.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.semantic_means",
        "run",
        "--output",
        "{run}"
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
      "timeout": 72000,
      "attempts": 1
    }
  ]
}
```
