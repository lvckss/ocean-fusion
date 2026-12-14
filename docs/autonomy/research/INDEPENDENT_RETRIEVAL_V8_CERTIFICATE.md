# Selección: reutilización y resumen de integridad explícito

Los64 procedimientos del V7 se completaron y verificaron, pero el
revisor pidió un resumen explícito de los checks en el JSON. Se conserva
su veto, se copian por SHA las predicciones y selecciones y se ejecuta de
nuevo el verificador. No se repite ningún ajuste ni se cambia el modelo.

```autonomy
{
  "enabled": true,
  "max_seconds": 3600,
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
    "experiments/research/jobs/retrieval.py",
    "experiments/results/research_bigfive_v1/items50/manifest.json",
    "experiments/results/research_bigfive_v1/items50/vectors.npy",
    "experiments/results/research_bigfive_v1/r3_independent_v4/selection.json",
    "experiments/results/research_bigfive_v1/retrieval_independent_v7/retrieval.json",
    "experiments/results/research_bigfive_v1/retrieval_independent_v7/state.json"
  ],
  "tasks": [
    {
      "id": "independent-retrieval",
      "criterion": "All64 preregistered independent retrieval procedures: baseline; R0 full-corpus controls and R1 seeded-random, R2 self-description and R3 IPIP50 frozen-MPNet retrieval, each32/128 posts with LUAR/MPNet mean+std and word+char TFIDF. All21 components individually and both separately fixed global/trait original-ensemble complements. Same five original outer folds and three inner folds, original author/label masks including real zeros, fit-local TFIDF/scalers/regularization and full tuned-branch crossfit to learn weights. No external OOF configuration, mode, selection or weight optimization; no best-OOF independent claim; keep every negative and complementary case. Select posts without labels or fitted population parameters and preserve selected original source rows. Do not regenerate post/item embeddings: verify and reuse exact existing IPIP50 query vectors. Reuse earlier three accepted R3-32 individual predictions only if procedure identity, folds/masks and sealed artifact hashes match exactly; otherwise refit honestly. Immutable exact-key primitive and baseline caches seeded into private write namespaces, no shared temp files. Stream one view at a time to bound memory. CPU branch independent of LLM generation, existing supervisor and cumulative measured resources; no purchases, test labels or human intervention. This completes the independent matched retrieval contrasts, not full P07/hybrid phase integration. Verify all six saved selection-file hashes and the exact1611-author ownership, unique row IDs and min(k,available) post counts before acceptance. The initial V5 run completed ten R0/control procedures but failed before selection due to a missing output directory; preserve the failed run and reuse exact completed fit caches, no scientific method change. Recovery after old controller/worker identities are confirmed absent and no final receipt exists. Preserve old partial61-procedure results and all complete fits. New numerical root cache identities may differ due to scale-fusion/guard metadata; actual raw tabular source and exact primitive grid keys remain unchanged. No old interrupted task acceptance is manufactured. This run reuses all64 complete raw predictions and selection files from V7 without any new fitting. Original V7 veto was missing explicit JSON verification summary; preserve it. Verify must actually check and then write selection_integrity_verification with six matched file hashes,9666 author-selection pairs, own-author rows, unique IDs, exact min(k,available) counts, bounds, and all64 prediction/receipt/fold/mask checks. Accept only that actual summary, not an inferred exit-code claim. Evaluation, data and predictions unchanged.",
      "command": [
        "{python}",
        "-c",
        "import json,shutil,sys\nfrom pathlib import Path\nfrom experiments.research.protocol import file_hash\nsource=Path(sys.argv[1]);output=Path(sys.argv[2])\nproof=json.loads((source/'retrieval.json').read_text())\nif not proof['complete'] or len(proof['experiments'])!=64:raise RuntimeError('Original contrast set incomplete')\nfor rec in proof['experiments'].values():\n folder=source/rec['directory']\n if file_hash(folder/'sealed_predictions.npy')!=rec['predictions_sha256'] or file_hash(folder/'fit_receipts.json')!=rec['fit_receipts_sha256']:raise RuntimeError('Original outputs changed')\n target=output/rec['directory'];target.mkdir(parents=True,exist_ok=True)\n for name in ('sealed_predictions.npy','fit_receipts.json'):shutil.copy2(folder/name,target/name)\nfor rec in proof['selections'].values():\n path=source/rec['file']\n if file_hash(path)!=rec['sha256']:raise RuntimeError('Original selection changed')\n target=output/rec['file'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)\nproof['reused_complete_results']={'run':str(source),'evidence_sha256':file_hash(source/'retrieval.json'),'new_model_fits':0,'raw_predictions_changed':False,'original_metadata_veto_preserved':True}\n(output/'retrieval.json').write_text(json.dumps(proof,indent=2)+'\n')\n",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1/retrieval_independent_v7",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.retrieval",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "retrieval.json",
      "timeout": 1800,
      "attempts": 1
    }
  ]
}
```
