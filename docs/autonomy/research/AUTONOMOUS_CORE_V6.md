# Continuación formal P00–P03 con auditoría MBTI negativa

Se reutilizan los400 votos y los ajustes previos únicamente tras comprobar
compatibilidad. El supervisor existente acepta cada fase. No se repite
inferencia LLM ni se habilita el MBTI que falló calidad. Los scores son
descriptivos y la selección sigue siendo exclusivamente interna. Esta
continuación no completa por sí sola el estudio.

```autonomy
{
  "enabled": true,
  "max_seconds": 86400,
  "max_codex_calls": 8,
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
    "bigfive/_simplex_large.py",
    "experiments/research/jobs/tests/test_simplex_scale.py",
    "experiments/research/jobs/tests/test_q1_bfi2.py",
    "docs/autonomy/research/revisions/20261212_recovery/numeric_integration.json",
    "docs/autonomy/research/revisions/20261212_recovery/baseline_compatibility.json",
    "docs/autonomy/research/revisions/20261212_recovery/core_continuation_v6/P02_audit_reuse.json",
    "experiments/results/research_bigfive_v1/p02_extraction_audit_v5/audit.json",
    "experiments/results/research_bigfive_v1/p02_extraction_audit_v5/state.json",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/change.json",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json"
  ],
  "tasks": [
    {
      "id": "p00",
      "criterion": "Fuentes y bindings reales cerrados; Protocolo y referencia reproducidos; Recursos y presupuesto viables; todos los gates científicos comunes. Autonomous continuation, same original five outer folds and three inner folds, complete tuned-branch crossfit and original masks. No external OOF configuration, component or weight optimization. No test labels and no new embeddings. Retain all negatives and complementarity. P02 reuses the already supervisor-accepted 400 actual blind LLM votes on exactly200 current deterministic training-only MBTI samples with exact bodies/proposals/model/prompt signatures; no new generation, no human validation. Its original .9 threshold failed; the core MUST exclude MBTI and P03 MUST use the registered zero-M4 fallback. Preserve independent raw-MBTI predictive results as exploratory, never reinterpret their gain as extractor validity. Source sample/reuse verification recorded in docs/autonomy/research/revisions/20261212_recovery/core_continuation_v6/P02_audit_reuse.json. P00/P01 execute and verify in this run with exact compatible caches, then the existing supervisor accepts prerequisites; no copied or forged done-state. Original corpus restoration C1 remains excluded, C0 unchanged. This finite contract ends after fullP03; P04-P10/allinventories/ROME remain mandatory and are not declared complete.",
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
      "criterion": "IDs/autores/folds/máscaras intactos; Cero resultados confirmados restaurados; Precisión de restauración >= 0.95; todos los gates científicos comunes. Autonomous continuation, same original five outer folds and three inner folds, complete tuned-branch crossfit and original masks. No external OOF configuration, component or weight optimization. No test labels and no new embeddings. Retain all negatives and complementarity. P02 reuses the already supervisor-accepted 400 actual blind LLM votes on exactly200 current deterministic training-only MBTI samples with exact bodies/proposals/model/prompt signatures; no new generation, no human validation. Its original .9 threshold failed; the core MUST exclude MBTI and P03 MUST use the registered zero-M4 fallback. Preserve independent raw-MBTI predictive results as exploratory, never reinterpret their gain as extractor validity. Source sample/reuse verification recorded in docs/autonomy/research/revisions/20261212_recovery/core_continuation_v6/P02_audit_reuse.json. P00/P01 execute and verify in this run with exact compatible caches, then the existing supervisor accepts prerequisites; no copied or forged done-state. Original corpus restoration C1 remains excluded, C0 unchanged. This finite contract ends after fullP03; P04-P10/allinventories/ROME remain mandatory and are not declared complete.",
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
      "id": "p02",
      "criterion": "Precisión autodeclarada >= 0.90; Observación no inferida por valor cero; Corpus por representación contrastados internamente; todos los gates científicos comunes. Autonomous continuation, same original five outer folds and three inner folds, complete tuned-branch crossfit and original masks. No external OOF configuration, component or weight optimization. No test labels and no new embeddings. Retain all negatives and complementarity. P02 reuses the already supervisor-accepted 400 actual blind LLM votes on exactly200 current deterministic training-only MBTI samples with exact bodies/proposals/model/prompt signatures; no new generation, no human validation. Its original .9 threshold failed; the core MUST exclude MBTI and P03 MUST use the registered zero-M4 fallback. Preserve independent raw-MBTI predictive results as exploratory, never reinterpret their gain as extractor validity. Source sample/reuse verification recorded in docs/autonomy/research/revisions/20261212_recovery/core_continuation_v6/P02_audit_reuse.json. P00/P01 execute and verify in this run with exact compatible caches, then the existing supervisor accepts prerequisites; no copied or forged done-state. Original corpus restoration C1 remains excluded, C0 unchanged. This finite contract ends after fullP03; P04-P10/allinventories/ROME remain mandatory and are not declared complete.",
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
      "criterion": "Equivalencia kernel lineal/concatenación <= 1e-8; Transformaciones y centrado exclusivamente train; Mismos bloques y datos por familia; todos los gates científicos comunes. Autonomous continuation, same original five outer folds and three inner folds, complete tuned-branch crossfit and original masks. No external OOF configuration, component or weight optimization. No test labels and no new embeddings. Retain all negatives and complementarity. P02 reuses the already supervisor-accepted 400 actual blind LLM votes on exactly200 current deterministic training-only MBTI samples with exact bodies/proposals/model/prompt signatures; no new generation, no human validation. Its original .9 threshold failed; the core MUST exclude MBTI and P03 MUST use the registered zero-M4 fallback. Preserve independent raw-MBTI predictive results as exploratory, never reinterpret their gain as extractor validity. Source sample/reuse verification recorded in docs/autonomy/research/revisions/20261212_recovery/core_continuation_v6/P02_audit_reuse.json. P00/P01 execute and verify in this run with exact compatible caches, then the existing supervisor accepts prerequisites; no copied or forged done-state. Original corpus restoration C1 remains excluded, C0 unchanged. This finite contract ends after fullP03; P04-P10/allinventories/ROME remain mandatory and are not declared complete.",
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
    }
  ]
}
```
