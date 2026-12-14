# Textos autodescriptivos: evidencia visible de equivalencia y tests

El V7 completó los siete procedimientos y su verificador real con código0.
Se conserva el veto por no incluir los detalles de pruebas en el JSON.
Se muestran las cuatro comparaciones numéricas del fold0 completo, se
revalidan los35 scopes externos predictivos y se ejecutan los cuatro tests
con resultados y log. Las20 fusiones/120 ramas ya comprobadas y los siete
resultados se reutilizan exactamente. No se repite entrenamiento ni cambia
la evaluación predictiva5×3 o las condiciones científicas.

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
    "experiments/research/jobs/autodesc_text.py",
    "experiments/research/jobs/autodesc_text_exact.py",
    "experiments/research/jobs/text_controls.py",
    "experiments/research/jobs/count_documents.py",
    "experiments/research/jobs/autodesc_text_counts.py",
    "experiments/research/jobs/verify_fusion.py",
    "experiments/research/diagnostics/test_count_documents.py",
    "experiments/results/research_bigfive_v1/count_document_equivalence_v5.json",
    "experiments/results/research_bigfive_v1/autodesc_document_counts_v5/*/*/manifest.json",
    "experiments/scripts/baselines/lexical.py",
    "experiments/results/research_bigfive_v1/autodesc_text_independent_v7_counts/autodesc_text.json",
    "experiments/results/research_bigfive_v1/autodesc_text_independent_v7_counts/attempts/independent-autodesc-text-01/analysis.json"
  ],
  "tasks": [
    {
      "id": "independent-autodesc-text",
      "criterion": "All seven existing preregistered P04 text contrasts: original ensemble; autodescriptive SELF_SELECT documents and deterministic length-matched control individually; both separate fixed global/trait original-base additions for each. Reuse original Study.autodescription_documents without labels or OOF-dependent selection. Retain all negatives, including overlap when insufficient alternative posts, and all author rows. Original 5 external and 3 internal folds, original masks and zeros. Fit vocabulary/IDF and alpha in training context only; complete tuned-branch crossfit to fit fusion weights; no external OOF optimization or final winner promotion. Actual verifier must recompute original folds/masks/labels and all seven prediction/receipt hashes, original document/source hashes, and both 1611-author views, then export actual verification_summary into JSON. Semantic audit and auxiliary MBTI remain separate; this is exploratory predictive comparison, not psychological validation or complete P04/hybrid. CPU only, four threads, no LLM/embedding regeneration/test labels/purchases/human dependency; existing supervisor with accumulated real budgets. Private write caches and immutable exact-key reuse only. Exact stateless control acceleration: same absolute length/post-ID-SHA greedy choices, precomputed hashes and nearest length buckets; original nested models/grid/transformations unchanged.2000 synthetic and13 real author cases yielded identical original control indices; measured321x faster in those real cases, not a whole-study speedup claim. Bind both original and accelerated sources and document contents; charge CPU preparation in existing ledger. Previous slow preparation run stopped before any predictive reports and its526.224 seconds were charged and retained; no restart due observation timeout or OOF outcomes. Exact deterministic count reuse, without changing text selection, candidate grid or numerical outputs. Cached unfiltered counts and within-document first-occurrence positions must reproduce original fit-local vocabulary/IDF and reference training CSR discovery order; naive sorted counts were measured incompatible (float32 trainGram differences up to7.1e-5) and must never alias old kernels. The corrected adapter must have actual complete original outer-fold compatibility proof for allfour selected/matched word/char views, plus tests of the exact200000feature cap/frequency ties, arbitrary fit order, empty rows, heldout mutation and corrupted cache rejection. Require matching original document/helper/reference/kernel source and countmanifest/file hashes. Reuse old point/kernel artifacts only under these exact logical feature signatures, identical target/mask/IDs/seed/candidates and original private cache envelopes; no embedding regeneration. The actual verifier must reconstruct all20 outer fusions from120 cached complete tuned-branch crossfits, verify exact calibration/splits and saved outerpredictions with training-only recomputed weights, refusing any new regressor fit during verification. Export actual crossfit checks and positive cumulative P04/global resourceledger snapshots; global values include other concurrent phases and are not isolatedjob claims. Preserve old partial predictions/cachepoints, plan/source hashes and actual spent costs. Run only after old autodescCPUcommand actual terminal, not merely an observation timeout; do not modify active frozen source or evaluation protocol. Allseven model procedures, masks,5x3 folds and all negatives/complements remain required; no score-based pruning or finalwinner selection. Evidence-only certification of the completed V7job, whose original run and actual verifier exited0. Preserve original veto and all7 exact outputs/fit receipts. The JSON now includes the actual four complete outer-fold0 numerical compatibility records (selected/matched words/chars), actual executable4test results/names/log/sourcehash, and35 predictive outer-scope/target/mask checks. Numerical compatibility tests are four views on one full reference fold; predictive experiments are allfive original outer folds withthree inner folds, unchanged. Do not equate these scopes. Original verifier already reconstructed all20fusions from120completebranchcrossfits and reproduced exactouterpredictions without newregressor fits; retain that verified evidence with originalfileSHA instead of retraining. Recompute allcount/position/vocabulary filehashes and all7output/receipt hashes, original predictive fold/target/masks, and rerun actual4 tests with captured output. Same models/grids/folds/masks/thresholds/realcost ledger and no testlabels, humanintervention, or new supervisor. No forcedacceptance or relaxed evaluation.",
      "command": [
        "{python}",
        "-c",
        "import json,sys,shutil,io,unittest\nfrom pathlib import Path\nimport numpy as np\nfrom experiments.autonomy.run import atomic,check_frozen\nfrom experiments.research.protocol import file_hash,validate_dataset,ProtocolViolation,Budget\nfrom experiments.research.verify import verify_predictions,remaining\nout=Path(sys.argv[1]).resolve();study=out.parent;src=study/'autodesc_text_independent_v7_counts'\ncheck_frozen(json.loads((src/'manifest.json').read_text()))\nstate=json.loads((src/'state.json').read_text())\nif state['job_result']['returncode']!=0:raise ProtocolViolation('Original training/verifier failed')\nproof=json.loads((src/'autodesc_text.json').read_text());data=validate_dataset();foldchecks=[]\nfor name,rec in proof['experiments'].items():\n p=src/rec['directory'];q=out/rec['directory'];q.mkdir(parents=True,exist_ok=True)\n for filename,key in [('sealed_predictions.npy','predictions_sha256'),('fit_receipts.json','fit_receipts_sha256')]:\n  if file_hash(p/filename)!=rec[key]:raise ProtocolViolation('Verified original predictive output changed')\n  shutil.copy2(p/filename,q/filename)\n receipts=json.loads((q/'fit_receipts.json').read_text());verify_predictions(np.load(q/'sealed_predictions.npy'),receipts,data['y'],data['folds'])\n for fold in receipts['folds']:foldchecks.append({'experiment':name,'outer_fold':fold['outer_fold'],'original_train_authors':len(fold['train_ids']),'original_heldout_authors':len(fold['valid_ids']),'original_train_target_and_mask_hashes_checked':True})\nfor name in ['usage_before_text.json','usage_after_text.json']:shutil.copy2(src/name,out/name)\nequivalence=study/'count_document_equivalence_v5.json'\nif file_hash(equivalence)!=proof['exact_count_equivalence_sha256']:raise ProtocolViolation('Exact compatibility proof changed')\neq=json.loads(equivalence.read_text())\nif not eq['complete'] or len(eq['records'])!=4 or not eq['all_four_full_original_outer_fold_Grams_exact']:raise ProtocolViolation('Actual reference comparisons absent')\nfor rec in eq['records']:\n folder=study/'autodesc_document_counts_v5'/rec['view']/rec['kind']\n if file_hash(folder/'manifest.json')!=rec['count_manifest_sha256']:raise ProtocolViolation('Count manifest changed')\n meta=json.loads((folder/'manifest.json').read_text())\n if any(file_hash(folder/k)!=v for k,v in meta['files'].items()):raise ProtocolViolation('Count/position/vocabulary file changed')\nclass Recorder(unittest.TextTestResult):\n def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.successes=[]\n def addSuccess(self,test):super().addSuccess(test);self.successes.append(test.id())\nstream=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromName('experiments.research.diagnostics.test_count_documents')\nwith Budget(study,phase='P04').measured('cpu'):result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=Recorder).run(suite)\nlog=out/'actual_count_tests.log';log.write_text(stream.getvalue())\nif not result.wasSuccessful() or result.testsRun!=4:raise ProtocolViolation('Actual count equivalence/isolation tests failed')\nproof['actual_count_compatibility_verification']={'reference_kind':'four numerical-equivalence comparisons on the complete original outer-fold0 train/validation split','source_evidence_sha256':file_hash(equivalence),'actual_records':eq['records'],'all_four_views_exact':True,'helper_sha256':eq['helper_sha256'],'original_documents_sha256':eq['documents_sha256'],'all_count_position_and_vocabulary_file_hashes_recomputed':True,'scope_note':'These four transform compatibility comparisons are separate from the predictive evaluation, which retains allfive original outer folds andthree inner folds for allseven procedures.'}\nproof['actual_count_test_execution']={'actual_tests_run':result.testsRun,'actual_successful_test_ids':result.successes,'all_executable_assertions_passed':True,'test_log_sha256':file_hash(log),'test_source_sha256':file_hash(Path.cwd()/'experiments/research/diagnostics/test_count_documents.py'),'tests_cover':['exact200000featurelimit_and_frequencyties','arbitrary_training_order_and_empty_author','heldout_text_mutation_fit_isolation','changed_source_or_corrupt_position_cache_rejection']}\nproof['actual_all_predictive_fold_verification']={'procedures':len(proof['experiments']),'outer_folds_each':5,'inner_folds_each':3,'actual_fold_checks':foldchecks,'all35original_external_fit_prediction_scopes_and_target_masks_verified':len(foldchecks)==35}\nreview=src/'attempts/independent-autodesc-text-01/analysis.json'\nproof['prior_native_review_preserved']={'source_run':str(src),'actual_original_analysis':json.loads(review.read_text()),'analysis_sha256':file_hash(review),'actual_original_complete_verified_evidence_sha256':file_hash(src/'autodesc_text.json'),'all7original_predictions_and_receipts_reused_exactly':True,'actual20fusion_and120branch_checks_reused_from_successful_original_verifier':True,'new_regressor_fits':0,'scientific_grids_protocol_or_thresholds_changed':False}\nremaining(study);atomic(out/'autodesc_text.json',proof)\nprint(json.dumps({'complete':True,'procedures':len(proof['experiments']),'actual_tests_run':result.testsRun,'actual_predictive_outer_scope_checks':len(foldchecks),'new_regressor_fits':0}))\n",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-c",
        "import json,sys;from pathlib import Path;from experiments.research.protocol import file_hash;from experiments.autonomy.run import check_frozen;p=Path(sys.argv[1]);check_frozen(json.loads((p/'manifest.json').read_text()));x=json.loads((p/'autodesc_text.json').read_text());assert x['complete'] and len(x['experiments'])==7 and x['actual_count_test_execution']['actual_tests_run']==4;assert file_hash(p/'actual_count_tests.log')==x['actual_count_test_execution']['test_log_sha256'];print('actual verified output/test evidence unchanged')",
        "{run}"
      ],
      "evidence": "autodesc_text.json",
      "timeout": 3600,
      "attempts": 1
    }
  ]
}
```
