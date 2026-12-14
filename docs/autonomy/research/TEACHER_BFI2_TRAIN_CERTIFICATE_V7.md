# Certificar las364 respuestas train ya completadas

Dos revisiones anteriores agotaron180s. Se conserva la generación original
y se vuelven a verificar sus archivos.600s de revisión; ninguna inferencia
ni ajuste nuevo. No es validación psicológica ni comparación Q1.

```autonomy
{
  "enabled": true,
  "max_seconds": 3600,
  "max_codex_calls": 2,
  "codex_timeout": 600,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/inference/teacher.py",
    "experiments/research/generation.py",
    "experiments/research/structured.py",
    "experiments/research/contexts.py",
    "experiments/research/selection.py",
    "experiments/research/questionnaires.py",
    "experiments/research/protocol.py",
    "experiments/research/diagnostics/questionnaire_pilot.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "data/models/research/qwen3_1_7b/source.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/inputs/authors.csv",
    "experiments/results/research_bigfive_v1/inputs/*-60.json",
    "experiments/results/research_bigfive_v1/inputs/ipip50.json",
    "experiments/research/inference/teacher_roster.py",
    "experiments/research/jobs/q1_bfi2.py",
    "bigfive/post_embeddings.py",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/change.json",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk08_train_remainder/state.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk08_train_remainder/teacher_chunk.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk08_train_remainder/teacher_generation_full.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk08_train_remainder/scope_request.json"
  ],
  "tasks": [
    {
      "id": "teacher-bfi2-chunk",
      "criterion": "Re-certify actual364 completed original BFI2 training responses plus924 prior native-accepted authors: complete1288 original train coverage. Original generation and originalverifier both exited0; two old native reviews timed out without a judgment. Preserve those failures, never treat them as accepted. Execute actual source-body/offset/owner and exact pinned model/prompt/batch4/greedy/decoder/file/context signatures checks for every newly certified file. Verify original full2.4MB generation sidecar, source scopes and immutable method files. The only protocol change since generation is auditable local review time/call allocation, scientific configurations/folds/masks/quality unchanged. Compact evidence lists every actual author/file/context hash and real execution outputs, omitting only duplicated token metadata that remain in original hashed sidecar. No new LLM generation, no regressor fitting, no target label input. This is inference provenance, not psychological validity nor Q1/CatBoost comparison. No test label file accessed; all original1288train stillrequired. Full1611 and otherinventories remainrequired. Never relax nested CV or claim original failed review accepted. Same existing supervisor; full verification before acceptance.",
      "command": [
        "{python}",
        "-c",
        "import json,sys\nfrom pathlib import Path\nfrom experiments.autonomy.run import atomic,check_frozen\nfrom experiments.research.protocol import ROOT,SPEC,ProtocolViolation,file_hash,Budget\nfrom experiments.research.inference.teacher_roster import accepted_authors,verify_calls\nout=Path(sys.argv[1]).resolve();study=out.parent;src=study/'teacher_bfi2_v5_chunk08_train_remainder'\ncheck_frozen(json.loads((out/'manifest.json').read_text()))\nrevision=ROOT/'docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6'\noriginal_manifest=json.loads((src/'manifest.json').read_text());oldspec=json.loads((revision/'PHASES.json').read_text());newspec=json.loads(SPEC.read_text())\nif {k:v for k,v in oldspec.items() if k!='budget'}!={k:v for k,v in newspec.items() if k!='budget'}:raise ProtocolViolation('Scientific protocol changed')\nfor name,sha in original_manifest['protected'].items():\n if Path(name)==SPEC:\n  if sha!=file_hash(revision/'PHASES.json'):raise ProtocolViolation('Wrong original protocol snapshot')\n elif file_hash(name)!=sha:raise ProtocolViolation('Original method/model/corpus source changed: '+name)\nstate=json.loads((src/'state.json').read_text())\nif state['status']!='budget_exhausted' or state['job_result']['returncode']!=0:raise ProtocolViolation('Original generation/verifier did not complete successfully')\nfor step in state['job_result']['steps']:\n if step['returncode']!=0:raise ProtocolViolation('Original actual method failed')\nfull=json.loads((src/'teacher_chunk.json').read_text());request=json.loads((src/'scope_request.json').read_text());fullside=src/full['full_generation_evidence']['file']\nif file_hash(fullside)!=full['full_generation_evidence']['sha256'] or file_hash(src/'scope_request.json')!=full['scope_request_sha256']:raise ProtocolViolation('Original scope/full generation changed')\nif request['scope']!='train' or request['required_authors']!=list(range(1288)):raise ProtocolViolation('Original training scope changed')\nprior=set(request['accepted_before_checkpoint']);expected=set(range(1288))-prior\nif len(prior)!=924 or not prior<=accepted_authors(study) or {c['author'] for c in full['calls']}!=expected or len(full['calls'])!=364:raise ProtocolViolation('Prior accepted plus new authors does not cover original1288')\nif full['target_labels_read'] or full['observed_label_files_read'] or full['real_regressors_trained']:raise ProtocolViolation('Supervised generation or false training claim')\nwith Budget(study,phase='P09').measured('cpu'):actual=verify_calls(study,full['calls'])\nproof={k:full[k] for k in ['complete','target_labels_read','test_target_labels_available','real_regressors_trained','model_repo','model_revision','attention_backend','batch_size','greedy','cache_binding_sha256','source_sha256','questionnaire_schema','roster_scope','required_roster_author_count','native_accepted_authors_before_checkpoint','certified_response_files','dataset_complete']}\nproof['calls']=[{k:c[k] for k in ['author','cache','sha256','context_sha256']} for c in full['calls']]\nproof.update(scope='original_BFI2_training_roster_recertification_not_Q1_or_psychological_validation',original_full_teacher_evidence={'path':str(src/'teacher_chunk.json'),'sha256':file_hash(src/'teacher_chunk.json')},original_full_generation_sidecar={'path':str(fullside),'sha256':file_hash(fullside)},original_failed_review_receipt_sha256=file_hash(src/'state.json'),operational_budget_revision_sha256=file_hash(revision/'change.json'),actual_verification_summary={**actual,'all1288_original_training_authors_covered_by_prior924_and_new364':True,'exact_original_train_scope_verified':True,'all_original_protected_sources_match_except_verified_review_budget_only_revision':True,'original_native_review_timeouts_retained':2,'original_generation_and_verifier_returncodes':[x['returncode'] for x in state['job_result']['steps']],'labels_used':False,'psychological_validity_claimed':False,'new_LLM_generations':0,'new_regressor_fits':0})\npath=out/'teacher_chunk.json'\nif sys.argv[2]=='run':atomic(path,proof)\nelse:\n if json.loads(path.read_text())!=proof:raise ProtocolViolation('Native compact certificate differs from actual source re-verification')\nprint(json.dumps({'complete':True,'actual_new_author_responses_verified':364,'original_training_roster':1288,'new_generations':0,'new_regressor_fits':0}))\n",
        "{run}",
        "run"
      ],
      "verify": [
        "{python}",
        "-c",
        "import json,sys\nfrom pathlib import Path\nfrom experiments.autonomy.run import atomic,check_frozen\nfrom experiments.research.protocol import ROOT,SPEC,ProtocolViolation,file_hash,Budget\nfrom experiments.research.inference.teacher_roster import accepted_authors,verify_calls\nout=Path(sys.argv[1]).resolve();study=out.parent;src=study/'teacher_bfi2_v5_chunk08_train_remainder'\ncheck_frozen(json.loads((out/'manifest.json').read_text()))\nrevision=ROOT/'docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6'\noriginal_manifest=json.loads((src/'manifest.json').read_text());oldspec=json.loads((revision/'PHASES.json').read_text());newspec=json.loads(SPEC.read_text())\nif {k:v for k,v in oldspec.items() if k!='budget'}!={k:v for k,v in newspec.items() if k!='budget'}:raise ProtocolViolation('Scientific protocol changed')\nfor name,sha in original_manifest['protected'].items():\n if Path(name)==SPEC:\n  if sha!=file_hash(revision/'PHASES.json'):raise ProtocolViolation('Wrong original protocol snapshot')\n elif file_hash(name)!=sha:raise ProtocolViolation('Original method/model/corpus source changed: '+name)\nstate=json.loads((src/'state.json').read_text())\nif state['status']!='budget_exhausted' or state['job_result']['returncode']!=0:raise ProtocolViolation('Original generation/verifier did not complete successfully')\nfor step in state['job_result']['steps']:\n if step['returncode']!=0:raise ProtocolViolation('Original actual method failed')\nfull=json.loads((src/'teacher_chunk.json').read_text());request=json.loads((src/'scope_request.json').read_text());fullside=src/full['full_generation_evidence']['file']\nif file_hash(fullside)!=full['full_generation_evidence']['sha256'] or file_hash(src/'scope_request.json')!=full['scope_request_sha256']:raise ProtocolViolation('Original scope/full generation changed')\nif request['scope']!='train' or request['required_authors']!=list(range(1288)):raise ProtocolViolation('Original training scope changed')\nprior=set(request['accepted_before_checkpoint']);expected=set(range(1288))-prior\nif len(prior)!=924 or not prior<=accepted_authors(study) or {c['author'] for c in full['calls']}!=expected or len(full['calls'])!=364:raise ProtocolViolation('Prior accepted plus new authors does not cover original1288')\nif full['target_labels_read'] or full['observed_label_files_read'] or full['real_regressors_trained']:raise ProtocolViolation('Supervised generation or false training claim')\nwith Budget(study,phase='P09').measured('cpu'):actual=verify_calls(study,full['calls'])\nproof={k:full[k] for k in ['complete','target_labels_read','test_target_labels_available','real_regressors_trained','model_repo','model_revision','attention_backend','batch_size','greedy','cache_binding_sha256','source_sha256','questionnaire_schema','roster_scope','required_roster_author_count','native_accepted_authors_before_checkpoint','certified_response_files','dataset_complete']}\nproof['calls']=[{k:c[k] for k in ['author','cache','sha256','context_sha256']} for c in full['calls']]\nproof.update(scope='original_BFI2_training_roster_recertification_not_Q1_or_psychological_validation',original_full_teacher_evidence={'path':str(src/'teacher_chunk.json'),'sha256':file_hash(src/'teacher_chunk.json')},original_full_generation_sidecar={'path':str(fullside),'sha256':file_hash(fullside)},original_failed_review_receipt_sha256=file_hash(src/'state.json'),operational_budget_revision_sha256=file_hash(revision/'change.json'),actual_verification_summary={**actual,'all1288_original_training_authors_covered_by_prior924_and_new364':True,'exact_original_train_scope_verified':True,'all_original_protected_sources_match_except_verified_review_budget_only_revision':True,'original_native_review_timeouts_retained':2,'original_generation_and_verifier_returncodes':[x['returncode'] for x in state['job_result']['steps']],'labels_used':False,'psychological_validity_claimed':False,'new_LLM_generations':0,'new_regressor_fits':0})\npath=out/'teacher_chunk.json'\nif sys.argv[2]=='run':atomic(path,proof)\nelse:\n if json.loads(path.read_text())!=proof:raise ProtocolViolation('Native compact certificate differs from actual source re-verification')\nprint(json.dumps({'complete':True,'actual_new_author_responses_verified':364,'original_training_roster':1288,'new_generations':0,'new_regressor_fits':0}))\n",
        "{run}",
        "verify"
      ],
      "evidence": "teacher_chunk.json",
      "timeout": 600,
      "attempts": 1
    }
  ]
}
```
