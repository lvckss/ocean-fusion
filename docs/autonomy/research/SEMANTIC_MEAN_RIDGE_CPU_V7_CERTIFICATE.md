# Controles semánticos: conciliación real del ledger compartido

Se conservan los13 resultados y las40 comprobaciones de crossfit del V6.
La segunda revisión solicitó atribuir el aumento global de44 ajustes: las
instantáneas muestran que pertenecen a P01 concurrente; P05 permanece en1740.
Se comprueban las diferencias por fase y su suma global, sin reentrenar ni
repetir las40 comprobaciones ya realizadas. Se conservan ambos vetos.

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
    "experiments/results/research_bigfive_v1/semantic_mean_ridge_cpu_v5/attempts/independent-semantic-means-01/analysis.json",
    "experiments/results/research_bigfive_v1/semantic_mean_ridge_cpu_v6_certificate/semantic_means.json",
    "experiments/results/research_bigfive_v1/semantic_mean_ridge_cpu_v6_certificate/actual_usage_before_certificate.json",
    "experiments/results/research_bigfive_v1/semantic_mean_ridge_cpu_v6_certificate/actual_usage_snapshot.json",
    "experiments/results/research_bigfive_v1/semantic_mean_ridge_cpu_v6_certificate/attempts/independent-semantic-means-01/analysis.json"
  ],
  "tasks": [
    {
      "id": "independent-semantic-means",
      "criterion": "All thirteen existing semantic mean-Ridge controls: original ensemble; big5_mpnet,mpnet,luar,qwen3 mean_ridge individually and both separate fixed global/trait original-base additions. Preserve original semantic_fold, seven ridge alphas, original train-only author-balanced post component moments normalization, five external and three internal folds, original author rows/masks/6404 observed targets and valid zero labels. CPU-only existing NumPy/SciPy ridge path; charge actual CPU and never start CUDA or allocate GPU. Complete tuned-branch crossfit to fit fusion weights within training; no OOF-external optimization, pruning by individual RMSE or final winner promotion. Actual verifier must export13 required case count, every prediction/fit-receipt hash and originalfold/mask/target hash checks and allfour moment sources. Reuse original embeddings, existing moments and completed native Ridge models only if exact source/code/fitIDs/alphas/training-target hash/normalizer scope match; private output namespaces, original data/models untouched. No new encoder/architecture, LLM or supervisor. Retain all negative individual and complement results. This independent CPU block is not the full P05 neural/architecture selector or hybrid consolidation. Real accumulated global/P05 budgets and no economic spending, test labels or human intervention. Posthoc actual verification of the already completed13 procedures; original run/verifier exited0 but native reviewer correctly requested explicit complete-branch crossfit and CPU-ledger evidence. Preserve original veto and all exact predictions/fit receipts. No new regressor training allowed: a raising budget rejects any attempted fit. Reconstruct actual calibration rows for every one of40 outer fusions from cached complete tuned branches, verify all three original meta splits and exact design equality, then recompute weights from outer-training labels only and reproduce saved outer predictions exactly. Export all40 checks and240 complete branch prediction checks. Snapshot the real usage ledger BEFORE any certification charge and afterwards, including positive original accumulated P05 and global CPU/wall charges and unchanged created; source Budget atomically charges both. Do not equate an assertion or exit0 with this actual verification. No changed protocol or model, no metric-dependent configuration and no review labelled human. The second review confirmed all40 real fusion checks but requested attribution of concurrent global charges. Reuse those actual40 checks and13 exact prediction/receipt artifacts; recompute accounting from the immutable before/after ledger snapshots. Global delta44 fits belongs entirely to concurrent P01, P05 stays1740; certificateP05 fit delta0. Global CPU/wall deltas equal P01 plus P05 verification charges. Explicitly show actual per-phase and global deltas, their checked equality to tolerance1e-10, positive original pre-certificateP05/globalCPU and actual certification CPUseconds. Zero-new-fit statement applies to certificate alone, never to all concurrent jobs. Keep both native vetoes and source snapshots; no new model training, no changed method or budget limits.",
      "command": [
        "{python}",
        "-c",
        "import json,sys,shutil,math\nfrom pathlib import Path\nfrom experiments.autonomy.run import atomic\nfrom experiments.research.protocol import file_hash,ProtocolViolation\nout=Path(sys.argv[1]).resolve();source=out.parent/'semantic_mean_ridge_cpu_v6_certificate'\nstate=json.loads((source/'state.json').read_text())\nif state['job_result']['returncode']!=0:raise ProtocolViolation('Original real verification failed')\nproof=json.loads((source/'semantic_means.json').read_text())\nfor rec in proof['experiments'].values():\n p=source/rec['directory'];q=out/rec['directory'];q.mkdir(parents=True,exist_ok=True)\n for name,key in [('sealed_predictions.npy','predictions_sha256'),('fit_receipts.json','fit_receipts_sha256')]:\n  if file_hash(p/name)!=rec[key]:raise ProtocolViolation('Original outputs changed')\n  shutil.copy2(p/name,q/name)\nfor name in ['actual_usage_before_certificate.json','actual_usage_snapshot.json']:shutil.copy2(source/name,out/name)\na=json.loads((out/'actual_usage_before_certificate.json').read_text());b=json.loads((out/'actual_usage_snapshot.json').read_text())\nif a['created']!=b['created'] or a['limits']!=b['limits']:raise ProtocolViolation('Original cumulative ledger reset')\nkeys=set(a['spent'])|set(b['spent']);dglobal={k:b['spent'].get(k,0)-a['spent'].get(k,0) for k in keys};phases={}\nfor phase in set(a['phase_spent'])|set(b['phase_spent']):\n d={k:b['phase_spent'].get(phase,{}).get(k,0)-a['phase_spent'].get(phase,{}).get(k,0) for k in keys}\n if any(d.values()):phases[phase]=d\nsums={k:sum(d[k] for d in phases.values()) for k in keys}\nif any(not math.isclose(dglobal[k],sums[k],rel_tol=0,abs_tol=1e-10) for k in keys):raise ProtocolViolation('Global charges do not reconcile with phase charges')\nif phases['P05']['fits']!=0 or phases['P05']['cpu_job_hours']<=0:raise ProtocolViolation('Certificate trained regressors or lacks actual CPUcharge')\nif a['phase_spent']['P05']['cpu_job_hours']<=0:raise ProtocolViolation('Original training CPUcharges absent')\nif proof['crossfit_verification']['actual_outer_fusions_verified']!=40:raise ProtocolViolation('Incomplete actual crossfit verification')\nproof['actual_cpu_budget_evidence']['concurrent_charge_reconciliation']={'actual_global_deltas':dglobal,'actual_per_phase_deltas':phases,'sum_phase_deltas':sums,'all_global_deltas_equal_sum_phase_deltas_with_tolerance_1e_10':True,'P05_certificate_new_regressor_fits':phases['P05']['fits'],'P05_certificate_CPU_seconds':phases['P05']['cpu_job_hours']*3600,'other_concurrent_phase_fit_charges':{p:d['fits'] for p,d in phases.items() if p!='P05'},'interpretation':'Global ledger is shared by concurrent native jobs. The44 additional fits came from P01; P05 remained1740 fits. Global CPU/wall deltas include P01 plus the separately charged CPU verification. Zero-new-fit claim is only for this certificate, not all concurrent experiments.'}\nreview=source/'attempts/independent-semantic-means-01/analysis.json'\nproof['budget_review_preserved']={'source_run':str(source),'source_evidence_sha256':file_hash(source/'semantic_means.json'),'actual_review':json.loads(review.read_text()),'analysis_sha256':file_hash(review),'actual40crossfit_checks_reused_without_recomputation':True,'all13predictions_and_receipts_reused_exactly':True}\natomic(out/'semantic_means.json',proof)\nprint(json.dumps({'complete':True,'global_fit_delta':dglobal['fits'],'P05_fit_delta':phases['P05']['fits'],'reconciled':True}))\n",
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
      "timeout": 3600,
      "attempts": 1
    }
  ]
}
```
