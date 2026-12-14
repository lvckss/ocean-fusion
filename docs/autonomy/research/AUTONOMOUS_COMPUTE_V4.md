# Investigación v4 — consumo real y resultados predictivos

Autorizada expresamente. Supervisor existente sin modificaciones. Se retiran
las cotas informativas de ajustes y tokens locales como causas de parada.
Se conservan recursos reales, consumo acumulado, folds, máscaras y test.
Los métodos/grids se congelan antes de observar los nuevos informes externos.
Primero resultados nested disponibles, pooling Ridge y recuperación independientes;
continúan corpus/MBTI/Kernel/Late/características. La continuación híbrida,
los experimentos LLM y ROME permanecen en el plan completo, no se marcan
terminados por completar este tramo. Cada rama costosa se trata separadamente.

```autonomy
{
  "enabled": true,
  "max_seconds": 2400000,
  "max_codex_calls": 24,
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
    "docs/autonomy/research/revisions/20261210_compute_budget_v4/before/experiments/research/tabular.py"
  ],
  "tasks": [
    {
      "id": "available-results",
      "criterion": "Report the two already complete individual nested experiments base/C0-words, all5 original outer folds and masks verified from untouched archived receipts, no retraining, no test labels. Descriptive RMSE/MAE/Pearson only under explicit v4 authorization; no external-score selection; do not claim full P01 acceptance.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "report-existing",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify-existing",
        "--output",
        "{run}"
      ],
      "evidence": "existing_nested_metrics.json",
      "timeout": 300,
      "attempts": 1
    },
    {
      "id": "p00",
      "criterion": "Fuentes y bindings reales cerrados; Protocolo y referencia reproducidos; Recursos y presupuesto viables; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. Descriptive per-completed-experiment metrics allowed by v4; never used for selection. Fit count and local-token counts are telemetry only; original actual CPU/GPU/memory/disk/time caps remain. Historical 25000-fit veto is superseded by explicit user authorization; cannot block this run. Verify actual limits and unchanged original folds/masks/test protection, existing embedding/source compatibility and real leakage tests. No new infrastructure or human approval.",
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
      "id": "independent-p06",
      "criterion": "Complete all5 outer/3 inner folds for the four preregistered LUAR pooling Ridge families S0-S3 and each addition to the original fully tuned ensemble. Same masks, fit-local transforms and full procedure crossfit. Retain all models and negatives. Publish descriptive metrics only; this independently evaluates existing methods and does not claim later full P06 hybrid/MLP consolidation. Real cumulative resource budgets; no fit-count cap or LLM requirement.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "independent",
        "--output",
        "{run}",
        "--phase",
        "P06"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify-independent",
        "--output",
        "{run}",
        "--phase",
        "P06"
      ],
      "evidence": "independent/P06/receipt.json",
      "timeout": 43200,
      "attempts": 1
    },
    {
      "id": "p01",
      "criterion": "IDs/autores/folds/máscaras intactos; Cero resultados confirmados restaurados; Precisión de restauración >= 0.95; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. Descriptive per-completed-experiment metrics allowed by v4; never used for selection. Fit count and local-token counts are telemetry only; original actual CPU/GPU/memory/disk/time caps remain.",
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
    },
    {
      "id": "independent-p07",
      "criterion": "Complete existing R1/R2/R3 at32/128 posts with LUAR/MPNet/TFIDF Ridge views, all individual and original-ensemble addition cases. Five original outer folds, three inner folds, original masks, train-only transformations; no individual RMSE pruning or external selection. Reuse existing post vectors and IPIP50 item vectors; no LLM response requirement. Independent diagnostic acceptance only, not later hybrid consolidation.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "independent",
        "--output",
        "{run}",
        "--phase",
        "P07"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify-independent",
        "--output",
        "{run}",
        "--phase",
        "P07"
      ],
      "evidence": "independent/P07/receipt.json",
      "timeout": 43200,
      "attempts": 1
    },
    {
      "id": "p02",
      "criterion": "Precisión autodeclarada >= 0.90; Observación no inferida por valor cero; Corpus por representación contrastados internamente; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. Descriptive per-completed-experiment metrics allowed by v4; never used for selection. Fit count and local-token counts are telemetry only; original actual CPU/GPU/memory/disk/time caps remain.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P02",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P02",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P02/receipt.json",
      "timeout": 38880,
      "attempts": 1
    },
    {
      "id": "p03",
      "criterion": "Equivalencia kernel lineal/concatenación <= 1e-8; Transformaciones y centrado exclusivamente train; Mismos bloques y datos por familia; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. Descriptive per-completed-experiment metrics allowed by v4; never used for selection. Fit count and local-token counts are telemetry only; original actual CPU/GPU/memory/disk/time caps remain.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P03",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P03",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P03/receipt.json",
      "timeout": 38880,
      "attempts": 1
    },
    {
      "id": "p04",
      "criterion": "Tasas con denominador seguro; Crossfit auxiliar subordinado a cada fit; Controles de volumen/terceros/negación; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. Descriptive per-completed-experiment metrics allowed by v4; never used for selection. Fit count and local-token counts are telemetry only; original actual CPU/GPU/memory/disk/time caps remain.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P04",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P04",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P04/receipt.json",
      "timeout": 58320,
      "attempts": 1
    }
  ]
}
```
