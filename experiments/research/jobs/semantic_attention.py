"""Original GPU mean-MLP/Shared/HTSA controls with real nested complementarity."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.native_semantic import NativeSemantic
from experiments.research.jobs.verify_native_semantic import audit_components
from experiments.research.jobs.verify_fusion import NoNewFits, verify_fixed_fusions
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ROOT, ProtocolViolation, file_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def build_components(study, private, budget):
    return {encoder+'-'+kind:NativeSemantic(study.bag(encoder),encoder,kind,
                private/(encoder+'__'+kind),budget) for encoder in ('big5_mpnet','mpnet','luar','qwen3')
            for kind in ('mean_mlp','shared','htsa')}


def run(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    study=Study(output);study.current='P05'
    atomic(output/'usage_before_semantics.json',json.loads((study.study/'usage.json').read_text()))
    with study.budget.measured('cpu'):
        tests=subprocess.run([sys.executable,'-m','unittest','experiments.research.diagnostics.test_native_semantic','-v'],
            cwd=ROOT,capture_output=True,text=True,timeout=300)
    (output/'actual_native_semantic_tests.log').write_text(tests.stdout+tests.stderr)
    if tests.returncode:
        raise ProtocolViolation('Native scope, cache and original-engine reuse tests failed')
    actual_tests=re.search(r'Ran (\d+) tests? in',tests.stderr)
    skipped=re.search(r'skipped=(\d+)',tests.stderr)
    if not actual_tests or int(actual_tests[1])!=2 or (skipped and int(skipped[1])):
        raise ProtocolViolation('Both actual native semantic integration tests must execute without skips')
    private=study.study/'numerical_semantic_attention_v6'
    components=build_components(study,private,study.budget)
    source=study.cache/'historical_base';target=private/'historical_base'
    for folder in [source]+[p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder,target/folder.relative_to(source))
    base=OriginalEnsemble(target,study.budget);suite={'base':base,**components}
    for name,p in components.items():
        for mode in ('global','trait'):
            suite['base+'+name+'-'+mode]=FixedFusion(base,p,private/'fusions'/name,mode)
    proof=dict(complete=False,scope='original_GPU_semantic_controls_not_full_P05_hybrid',
        outer_folds=5,inner_folds=3,original_optimizer_candidates=2,
        actual_device='cuda',actual_dtype='bfloat16_autocast_float32_attention',
        original_native_model_and_semantic_fold_used=True,
        old_contexts_with24anchors_not_aliased=True,
        old_fit_reuse_requires_exact_native_source_device_labels_masks_ids_seeds_epochs=True,
        post_embeddings_regenerated=False,test_labels_used=False,
        external_scores_used_for_selection=False,negative_results_retained=True,
        individual_and_complementarity_complete=False,
        test_log_sha256=file_hash(output/'actual_native_semantic_tests.log'),
        actual_test_results=dict(executed=int(actual_tests[1]),failures=0,errors=0,skipped=0),
        component_identities={n:p.identity for n,p in components.items()},experiments={})
    for name,p in suite.items():
        path=output/'experiments'/name
        if not (path/'fit_receipts.json').exists():
            nested_outer(p,study.data['y'],study.data['folds'],path)
        report=report_experiment(study,'original-GPU-semantics',name,path)
        proof['experiments'][name]=dict(directory=str(path.relative_to(output)),metrics=report['metrics'],
            predictions_sha256=report['predictions_sha256'],fit_receipts_sha256=report['fit_receipts_sha256'])
        atomic(output/'partial.json',proof);remaining(output.parent)
    proof.update(complete=True,individual_and_complementarity_complete=True)
    atomic(output/'semantic_attention.json',proof)
    return proof


def verify(output):
    check_frozen(json.loads((output/'manifest.json').read_text()))
    proof=json.loads((output/'semantic_attention.json').read_text())
    study=Study(output);study.current='P05';private=study.study/'numerical_semantic_attention_v6'
    components=build_components(study,private,NoNewFits())
    expected={'base'}|set(components)|{'base+'+n+'-'+m for n in components for m in ('global','trait')}
    if (not proof['complete'] or len(expected)!=37 or set(proof['experiments'])!=expected
            or proof['external_scores_used_for_selection']
            or proof['component_identities']!={n:p.identity for n,p in components.items()}
            or proof['test_log_sha256']!=file_hash(output/'actual_native_semantic_tests.log')):
        raise ProtocolViolation('Original GPU semantic procedures incomplete or changed')
    data=validate_dataset()
    for rec in proof['experiments'].values():
        path=output/rec['directory']
        if file_hash(path/'sealed_predictions.npy')!=rec['predictions_sha256'] or file_hash(path/'fit_receipts.json')!=rec['fit_receipts_sha256']:
            raise ProtocolViolation('Native semantic predictions or receipts changed')
        verify_predictions(np.load(path/'sealed_predictions.npy'),
            json.loads((path/'fit_receipts.json').read_text()),data['y'],data['folds'])
    base=OriginalEnsemble(private/'historical_base',NoNewFits())
    with study.budget.measured('cuda'):
        fusions=verify_fixed_fusions(study,base,components,private,output,proof['experiments'])
        native=audit_components(components,data['y'])
    if native['actual_contexts_verified']!=240 or native['actual_checkpoint_references_verified']!=3360:
        raise ProtocolViolation('All20 actual contexts per original GPU semantic component required')
    atomic(output/'actual_native_checkpoint_checks.json',native)
    before=json.loads((output/'usage_before_semantics.json').read_text())
    after=json.loads((output.parent/'usage.json').read_text())
    if before['created']!=after['created'] or before['limits']!=after['limits']:
        raise ProtocolViolation('Original accumulated semantic resource ledger reset or limits changed')
    atomic(output/'usage_after_semantics.json',after)
    proof['actual_verification_summary']=dict(procedures_verified=len(expected),
        actual_original_outer_predictions_and_masks_checked=5*len(expected),
        actual_contexts_verified=native['actual_contexts_verified'],
        actual_unique_checkpoints_verified=native['actual_unique_checkpoints_verified'],
        actual_checkpoint_references_verified=native['actual_checkpoint_references_verified'],
        actual_outer_fusions_verified=fusions['actual_outer_fusions_verified'],
        actual_complete_branch_crossfits_verified=fusions['actual_complete_branch_crossfits_verified'],
        actual_original_observed_targets=int(np.isfinite(data['y']).sum()),
        new_training_or_inference_in_checkpoint_audit=0,new_fits_in_fusion_verifier=0,
        checkpoint_checks_sha256=file_hash(output/'actual_native_checkpoint_checks.json'),
        actual_test_log_sha256=proof['test_log_sha256'],
        actual_test_results=proof['actual_test_results'],
        actual_shared_global_spending=after['spent'],actual_shared_P05_spending=after['phase_spent']['P05'],
        shared_ledger_and_historical_training_seconds_are_not_isolated_experiment_cost=True,
        usage_before_sha256=file_hash(output/'usage_before_semantics.json'),
        usage_after_sha256=file_hash(output/'usage_after_semantics.json'))
    remaining(output.parent);atomic(output/'semantic_attention.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=(run if args.action=='run' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'],procedures=len(value['experiments']))))
