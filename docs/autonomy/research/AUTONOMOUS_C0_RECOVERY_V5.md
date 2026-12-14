# Recuperación numérica C0 con fuentes nuevas

Se completa P00/P01 usando el supervisor original y las cachés verificadas.
Los procesos anteriores ya no existen y carecen de recibo terminal; se
conservan íntegros, sin marcar su trabajo parcial como aceptado. La revisión
retira solo el fallo de implementación de8 ramas y mantiene el mismo
objetivo, folds, máscaras y selección interna. Las auditorías GPU de fases
posteriores se programan aparte mientras continúa la generación BFI2.

```autonomy
{
  "enabled": true,
  "max_seconds": 86400,
  "max_codex_calls": 6,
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
    "bigfive/_simplex_large.py",
    "experiments/research/jobs/tests/test_simplex_scale.py",
    "experiments/research/jobs/tests/test_q1_bfi2.py",
    "docs/autonomy/research/revisions/20261212_recovery/numeric_integration.json",
    "docs/autonomy/research/revisions/20261212_recovery/baseline_compatibility.json"
  ],
  "tasks": [
    {
      "id": "p00",
      "criterion": "Fuentes y bindings reales cerrados; Protocolo y referencia reproducidos; Recursos y presupuesto viables; todos los gates cient\u00edficos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. Descriptive per-completed-experiment metrics allowed by v4; never used for selection. Fit count and local-token counts are telemetry only; original actual CPU/GPU/memory/disk/time caps remain. Historical 25000-fit veto is superseded by explicit user authorization; cannot block this run. Verify actual limits and unchanged original folds/masks/test protection, existing embedding/source compatibility and real leakage tests. No new infrastructure or human approval. Recovery after verified absent old process identities and no terminal receipts: do not claim old interrupted jobs succeeded. All prior source snapshots and partial results retained. Large fusion now supports all branches with identical convex objective;<=8 follows historical exact path. Actual integrated public solver and cached baseline fivefold bit-equivalence verified; existing P00 guard now includes10 scale/identity/Q1 regressions. Large fusion cache identity binds solver files; original tabular.py and exact Gram/grid cache keys unchanged. Legacy baseline reuse requires accepted P00, matching archived native numeric AST, exact train/predict IDs, labels/masks and seed. All descriptive external scores remain unoptimized. This contract ends after full P01 to keep GPU audits separate from ongoing teacher generation; later phases remain required.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P00",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P00",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P00/receipt.json",
      "timeout": 9720,
      "attempts": 1
    },
    {
      "id": "p01",
      "criterion": "IDs/autores/folds/m\u00e1scaras intactos; Cero resultados confirmados restaurados; Precisi\u00f3n de restauraci\u00f3n >= 0.95; todos los gates cient\u00edficos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. Descriptive per-completed-experiment metrics allowed by v4; never used for selection. Fit count and local-token counts are telemetry only; original actual CPU/GPU/memory/disk/time caps remain. Recovery after verified absent old process identities and no terminal receipts: do not claim old interrupted jobs succeeded. All prior source snapshots and partial results retained. Large fusion now supports all branches with identical convex objective;<=8 follows historical exact path. Actual integrated public solver and cached baseline fivefold bit-equivalence verified; existing P00 guard now includes10 scale/identity/Q1 regressions. Large fusion cache identity binds solver files; original tabular.py and exact Gram/grid cache keys unchanged. Legacy baseline reuse requires accepted P00, matching archived native numeric AST, exact train/predict IDs, labels/masks and seed. All descriptive external scores remain unoptimized. This contract ends after full P01 to keep GPU audits separate from ongoing teacher generation; later phases remain required.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P01",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P01",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P01/receipt.json",
      "timeout": 38880,
      "attempts": 1
    }
  ]
}
```
