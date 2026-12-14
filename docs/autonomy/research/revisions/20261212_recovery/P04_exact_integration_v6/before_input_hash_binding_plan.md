# P04 con conteos exactos y dependencias aceptadas reales

Contrato preparado; no iniciado. Requiere P03 aceptado y las300 revisiones
LLM de sus150 muestras originales. Se utiliza el supervisor y pipeline
existentes. Solo se evita la tokenización repetida; selección y ajustes
siguen dentro de cada entrenamiento. No se copian estados de aceptación.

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
    "bigfive/_simplex_large.py",
    "experiments/research/jobs/tests/test_simplex_scale.py",
    "experiments/research/jobs/tests/test_q1_bfi2.py",
    "docs/autonomy/research/revisions/20261212_recovery/numeric_integration.json",
    "docs/autonomy/research/revisions/20261212_recovery/baseline_compatibility.json",
    "docs/autonomy/research/revisions/20261212_recovery/core_continuation_v6/P02_audit_reuse.json",
    "experiments/results/research_bigfive_v1/p02_extraction_audit_v5/audit.json",
    "experiments/results/research_bigfive_v1/p02_extraction_audit_v5/state.json",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/change.json",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json",
    "experiments/research/jobs/cached_core.py",
    "experiments/research/jobs/count_documents.py",
    "experiments/research/diagnostics/test_cached_core.py",
    "experiments/research/diagnostics/test_count_documents.py",
    "experiments/results/research_bigfive_v1/autonomous_after_core_v6/parent_contract.json",
    "experiments/results/research_bigfive_v1/count_document_equivalence_v5.json",
    "experiments/results/research_bigfive_v1/autodesc_text_independent_v8_certificate/autodesc_text.json",
    "docs/autonomy/research/revisions/20261212_recovery/P04_exact_integration_v6/actual_component_compatibility.json"
  ],
  "tasks": [
    {
      "id": "p04",
      "criterion": "Tasas con denominador seguro; Crossfit auxiliar subordinado a cada fit; Controles de volumen/terceros/negación; todos los gates científicos comunes. Same existing supervisor and original pipeline, full phase not a reduced independent subset. P03 prerequisite and P02 source-quality decisions refer to genuine native-accepted parent receipts, never copied done-state; hashes and parent-manifest lineage are checked. MBTI audit failed .9: preserve exclusion and do not reintroduce auxiliary/explicit MBTI. Original150sample/300blindLLMvote P04 audit and unchanged original threshold0.0, exploratory consensus never human validation. Reuse its exact fixed samples/bodies/proposals/model/prompt/caches if verified. Exact existing selected and matched full1611-document count stores replace only stateless tokenization; all frequency/vocabulary/IDF fitting remains local to each train. Existing accepted numerical proof:4views on originalfold0; predictive models still all5outerx3inner and complete branchcrossfit. Actual two full-roster procedure identities equal reference, including descendant reconstruction. Five actual cache/provenance/Gram tests executed and exported before fitting. Every individual/complement/joint/leave-one-branch contrast remains; no outerOOF selection or individualRMSE pruning. New unseen contexts still train independently. No regeneratedpostembeddings, source thresholds or testlabels. Preserve original resource ledgers and all negatives. This contract ends atP04; remainingP05-P10/allinventories/ROME are required, not declared complete.",
      "command": [
        "{python}",
        "-c",
        "import json,sys\nfrom pathlib import Path\nfrom experiments.research.jobs.cached_core import execute\nfrom experiments.research.protocol import ROOT,file_hash,ProtocolViolation\nfrom experiments.autonomy.run import atomic\nout=Path(sys.argv[1]).resolve();action=sys.argv[2]\ncompat_path=ROOT/'docs/autonomy/research/revisions/20261212_recovery/P04_exact_integration_v6/actual_component_compatibility.json'\ncompat=json.loads(compat_path.read_text())\nif compat['source_sha256']!=file_hash(ROOT/'experiments/research/jobs/cached_core.py'):raise ProtocolViolation('Actual count integration proof is for another source')\neq=json.loads((out.parent/'count_document_equivalence_v5.json').read_text())\nif compat['existing_numerical_equivalence_sha256']!=file_hash(out.parent/'count_document_equivalence_v5.json'):raise ProtocolViolation('Numerical reference proof changed')\nif action=='run':\n proof=execute(out,'P04','run')\n proof['existing_pipeline_cache_adapter'].update(actual_full_roster_component_identity_checks=compat['records'],actual_frozen_numeric_reference_tests=eq['records'],numeric_reference_scope='all4 views on originalouterfold0, predictive evaluation still all5x3',actual_component_compatibility_sha256=file_hash(compat_path))\n atomic(out/'phases/P04/receipt.json',proof)\nelse:\n proof=json.loads((out/'phases/P04/receipt.json').read_text())\n if proof['existing_pipeline_cache_adapter']['actual_full_roster_component_identity_checks']!=compat['records'] or proof['existing_pipeline_cache_adapter']['actual_frozen_numeric_reference_tests']!=eq['records']:raise ProtocolViolation('Actual numerical evidence changed')\n execute(out,'P04','verify')\nprint(json.dumps({'phase':'P04','action':action,'complete':True}))\n",
        "{run}",
        "run"
      ],
      "verify": [
        "{python}",
        "-c",
        "import json,sys\nfrom pathlib import Path\nfrom experiments.research.jobs.cached_core import execute\nfrom experiments.research.protocol import ROOT,file_hash,ProtocolViolation\nfrom experiments.autonomy.run import atomic\nout=Path(sys.argv[1]).resolve();action=sys.argv[2]\ncompat_path=ROOT/'docs/autonomy/research/revisions/20261212_recovery/P04_exact_integration_v6/actual_component_compatibility.json'\ncompat=json.loads(compat_path.read_text())\nif compat['source_sha256']!=file_hash(ROOT/'experiments/research/jobs/cached_core.py'):raise ProtocolViolation('Actual count integration proof is for another source')\neq=json.loads((out.parent/'count_document_equivalence_v5.json').read_text())\nif compat['existing_numerical_equivalence_sha256']!=file_hash(out.parent/'count_document_equivalence_v5.json'):raise ProtocolViolation('Numerical reference proof changed')\nif action=='run':\n proof=execute(out,'P04','run')\n proof['existing_pipeline_cache_adapter'].update(actual_full_roster_component_identity_checks=compat['records'],actual_frozen_numeric_reference_tests=eq['records'],numeric_reference_scope='all4 views on originalouterfold0, predictive evaluation still all5x3',actual_component_compatibility_sha256=file_hash(compat_path))\n atomic(out/'phases/P04/receipt.json',proof)\nelse:\n proof=json.loads((out/'phases/P04/receipt.json').read_text())\n if proof['existing_pipeline_cache_adapter']['actual_full_roster_component_identity_checks']!=compat['records'] or proof['existing_pipeline_cache_adapter']['actual_frozen_numeric_reference_tests']!=eq['records']:raise ProtocolViolation('Actual numerical evidence changed')\n execute(out,'P04','verify')\nprint(json.dumps({'phase':'P04','action':action,'complete':True}))\n",
        "{run}",
        "verify"
      ],
      "evidence": "phases/P04/receipt.json",
      "timeout": 58320,
      "attempts": 1
    }
  ]
}
```
