# ROME BFI-2: regresión continua y complementariedad

12/12/2026. Q1 aceptado antes de crear la implementación. Se ejecutan las 26
configuraciones neuronales previstas, cinco familias y selector completo: 19
procedimientos individuales y complementarios. CUDA FP32 explícita. Solo 60
preguntas nuevas; se reutilizan todos los embeddings de publicaciones.

La espera al proceso GPU actual ocurre dentro del comando del supervisor.
Recursos globales/P09 acumulados y paradas técnicas intactos. Se actualizará la
estimación desde los tiempos reales de estos fits, sin reducir su nested CV.
Una parada real no completaría el estudio. Las respuestas greedy no constituyen
autoinformes ni validación psicológica.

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
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json",
    "experiments/research/rome/*.py",
    "experiments/research/jobs/rome_bfi2.py",
    "experiments/research/diagnostics/test_rome_regression.py",
    "docs/autonomy/research/revisions/20261212_recovery/ROME_after_Q1_v6/IMPLEMENTATION_DECISIONS.md",
    "docs/autonomy/research/revisions/20261212_recovery/ROME_after_Q1_v6/Q1_prerequisite_before_implementation.json",
    "docs/autonomy/research/revisions/20261212_recovery/rome_reference_v6/source_check.json",
    "docs/autonomy/research/revisions/20261212_recovery/rome_reference_v6/scripts/*.txt",
    "experiments/results/research_bigfive_v1/q1_bfi2_first_v10/q1_bfi2.json",
    "experiments/results/research_bigfive_v1/q1_bfi2_first_v10/state.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5/binding.json",
    "experiments/results/semantic_mil_v1/author_moments/luar/*.npy",
    "experiments/results/semantic_mil_v1/author_moments/luar/manifest.json",
    "docs/autonomy/research/revisions/20261212_recovery/ROME_after_Q1_v6/GPU_predecessor.json"
  ],
  "tasks": [
    {
      "id": "rome-bfi2-continuous",
      "criterion": "Complete original five outer / three inner nested CV for all 1288 training authors with original 36 missing labels and valid zero labels. Preserve all 26 original configurations: Q0 (2), Q2 (4), Q3 (8), Q3-P (8), Q3-noaux (4). Five family selectors plus all-26 selector, each individually and as fixed global/trait complement to original C0 ensemble: 19 procedures. Learn fusion weights from complete retuned branch crossfits. Dense experts, hidden 16, dropout .2, two original AdamW settings, max 25 epochs and patience 5 per stage, .2 separate internal-training stopping subset, stable global candidate seeds, median selected Answer/Detect epochs and second seed without reselection. Fit-only normalization, auxiliary values/masks, priors and all selection. Q1 was native accepted before implementation; verify its exact evidence. Original teacher accepts no labels; load only exact accepted 1288 training responses. No heldout teacher values OR author item missingness at inference: Answer predicts from LUAR mean and frozen question/domain vectors; availability is ever observed on fit train plus known post nonemptiness. Q0/noaux never read teacher arrays, including pretraining. Author-balanced masked auxiliary SmoothL1 and Big Five MSE/10000; retain every author and valid zero. Reverse scoring only in domain fusion. Uniform main priors; Q3-P fit-only abs Pearson with at least 20 finite pairs, normalize within domain and uniform fallback. No invented reliability. Reuse LUAR post embeddings/moments; encode only 60 BFI2 question texts with pinned MPNet. Shared fixed-model caches bind exact fit/stop labels, masks, features, IDs, seed, config, epochs, source, device and dtype; resumable optimizer and RNG. Explicit CUDA FP32, no cross-device/BF16 cache aliases. Real CPU tests include five outer/three inner folds, excluded-label mutation, missing/zero gradients, teacher-free inference, noaux reader rejection, priors, exact cached nested replay and mask tampering rejection. Actual verifier checks all 19 prediction/receipt hashes, 60 outer fusions, 360 complete branch crossfits, 120 selected contexts and all actual checkpoint references. Reconstruct inner selection, stage epochs and replica with NoNewFits. No encoder or regressor training during verification. Keep every negative and complement; outer scores descriptive and exploratory only, never OOF optimization or independent best-winner claims. No psychological validity or PANDORA transfer claim. This standalone BFI2 architecture comparison does not complete full P09, other-inventory Q1, final hybrid or study. Keep original cumulative created/limits/spending and shared resource attribution. Existing supervisor unchanged. Serialize behind verified GPU worker 769680 until device free; waiting is operational only, independent of predecessor scientific acceptance, and charged as active wall rather than GPU compute. No human intervention, new infrastructure or economic spending. Exact details in frozen IMPLEMENTATION_DECISIONS.md.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.rome_bfi2",
        "run",
        "--output",
        "{run}",
        "--gpu-predecessor",
        "769680,9e024d10-4eb5-440f-9cf9-808e43f06ef1,1923143"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.rome_bfi2",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "rome_bfi2.json",
      "timeout": 85000,
      "attempts": 1
    }
  ]
}
```
