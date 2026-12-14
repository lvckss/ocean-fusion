"""Matched original Kernel/Late contrasts with accepted zero-M4 fallback.

Reuse original estimators, fixed fusion procedures, caches and supervisor.
The ongoing full adaptive P03 is a different procedure and remains untouched.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch
from sklearn.model_selection import KFold

from bigfive.fusion import fit_convex_fusion,predict_convex_fusion
from experiments.autonomy.run import atomic,check_frozen
from experiments.research.jobs.cached_core import accepted_record
from experiments.research.jobs.fixed_fusion import FixedFusion,link_completed
from experiments.research.jobs.kernels import FixedJoint
from experiments.research.jobs.retrieval import seed_primitive_cache
from experiments.research.jobs.verify_fusion import NoNewFits,verify_fixed_fusions
from experiments.research.methods import kernel_methods,ridge_candidates,tabular
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study,report_experiment,accepted_phase_quality
from experiments.research.protocol import ROOT,ProtocolViolation,Targets,file_hash,array_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining,verify_predictions


def quality_dependency(study):
    origin,path,accepted,proof=accepted_record(study/'autonomous_core_v6','P02')
    allowed,decision=accepted_phase_quality(origin,'P02')
    if allowed or not proof['quality_branch_blocked']:
        raise ProtocolViolation('This registered contrast requires the genuine quality-excluded M4 fallback')
    return dict(run=str(origin),task='p02',evidence=str(path.relative_to(origin)),
        evidence_sha256=accepted['evidence_sha256'],decision=decision)


def build(study,private,budget):
    raw=study.corpus_blocks('C0')
    blocks={name:raw[name] for name in ('words','chars','style')}
    blocks['mbti']=np.zeros_like(raw['M4']);empty=raw['post_counts']==0
    components=kernel_methods(blocks,private/'components',empty,budget)
    late={name:tabular(blocks,ridge_candidates(name,[name]),private/'late'/name,empty,budget) for name in blocks}
    for procedure in list(components.values())+list(late.values()):procedure.numeric_cache=private/'kernels'
    for mode in ('global','trait'):components['F0-'+mode]=FixedJoint(late,private/'late-fusion',mode)
    return components,late,dict(M4_shape=list(blocks['mbti'].shape),M4_sha256=array_hash(blocks['mbti']),
        actual_nonzero_M4_entries=int(np.count_nonzero(blocks['mbti'])),C0_source_unchanged=True)


def verify_late_contexts(components,late,y,folds):
    checks=[]
    for outer in range(5):
        fit=np.flatnonzero(folds!=outer);valid=np.flatnonzero(folds==outer);seed=20261125+outer+1
        parent=Targets(fit,y[fit]);contexts=[(parent,valid,seed)]
        for meta,(inside,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(fit)):
            contexts.append((parent.subset(fit[inside]),fit[heldout],seed+1000+meta+1))
        for scope,rows,local_seed in contexts:
            for mode in ('global','trait'):
                cached=components['F0-'+mode].joint.fit_mode(scope,rows,local_seed,mode)
                design=np.empty((len(scope.ids),len(late),5));scopes=[]
                for i,(inside,heldout) in enumerate(KFold(3,shuffle=True,random_state=local_seed).split(scope.ids)):
                    child=scope.subset(scope.ids[inside]);held=scope.ids[heldout]
                    for j,branch in enumerate(late.values()):
                        design[heldout,j]=branch.predict(child,held,local_seed+1000+i+1)['predictions']
                    scopes.append(dict(fit=child.audit(),valid=held.tolist()))
                weights=fit_convex_fusion(scope.values,design,mode)
                if (cached['calibration_scopes']!=scopes or cached['fit_audit']!=scope.audit()
                        or cached['branch_names']!=list(late) or cached['mode']!=mode
                        or not np.array_equal(cached['weights']['weights'],weights['weights'])):
                    raise ProtocolViolation('Late-fusion weights/scopes differ from complete tuned-branch crossfit')
                external=np.stack([b.predict(scope,rows,local_seed)['predictions'] for b in late.values()],1)
                if not np.array_equal(cached['predictions'],predict_convex_fusion(weights,external)):
                    raise ProtocolViolation('Late-fusion cached heldout predictions changed')
                checks.append(dict(outer_fold=outer,mode=mode,fit_authors=len(scope.ids),valid_authors=len(rows),
                    complete_late_branch_crossfits_checked=3*len(late),design_sha256=array_hash(design)))
    return dict(actual_late_weight_contexts_verified=len(checks),
        actual_complete_late_branch_crossfits_verified=sum(c['complete_late_branch_crossfits_checked'] for c in checks),
        new_regressor_fits=0,checks=checks)


def run(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    study=Study(output);study.current='P03';dependency=quality_dependency(study.study)
    atomic(output/'usage_before_kernels.json',json.loads((study.study/'usage.json').read_text()))
    with study.budget.measured('cpu'):
        tests=subprocess.run([sys.executable,'-m','unittest',
            'experiments.research.diagnostics.test_kernels_zero_mbti','-v'],cwd=ROOT,capture_output=True,text=True,timeout=300)
        log=output/'actual_late_context_tests.log';log.write_text(tests.stdout+tests.stderr)
        count=re.search(r'Ran (\d+) tests? in',tests.stderr)
        if tests.returncode or not count or int(count[1])!=2 or 'skipped=' in tests.stderr:
            raise ProtocolViolation('Actual late-fusion ancestry/weight corruption tests failed')
        private=study.study/'numerical_kernels_zero_mbti_v8'
        seeded=seed_primitive_cache(study.study/'kernel_cache_v4',private/'kernels')
        source=study.cache/'historical_base';target=private/'historical_base'
        for folder in [source]+[p for p in source.rglob('*') if p.is_dir()]:link_completed(folder,target/folder.relative_to(source))
        components,late,policy=build(study,private,study.budget)
        base=OriginalEnsemble(target,study.budget)
    suite={'base':base,**components}
    for name,p in components.items():
        for mode in ('global','trait'):suite['base+'+name+'-'+mode]=FixedFusion(base,p,private/'fusions'/name,mode)
    proof=dict(complete=False,scope='matched_kernel_late_zero_M4_not_full_adaptive_P03',
        input_quality_dependency=dependency,input_policy=policy,same_inputs_for_all_methods=['words','chars','style','M4_zero'],
        outer_folds=5,inner_folds=3,test_labels_used=False,external_scores_used_for_selection=False,
        negative_results_retained=True,individual_and_complementarity_complete=False,
        original_F1_candidates=36,original_F2_candidates=72,original_selector_candidates=108,
        post_embeddings_regenerated=False,raw_MBti_reintroduced=False,supervisor_changed=False,
        human_validation=False,psychological_validity_claimed=False,actual_device='cpu',
        fixed_global_and_trait_modes_both_retained=True,earlier_raw_M4_results_preserved=True,
        actual_tests=dict(executed=2,failures=0,errors=0,skipped=0,log_sha256=file_hash(log)),
        seeded_complete_primitive_cache_files=seeded,experiments={})
    for name,p in suite.items():
        path=output/'experiments'/name
        if not (path/'fit_receipts.json').exists():nested_outer(p,study.data['y'],study.data['folds'],path)
        report=report_experiment(study,'matched-kernel-late-zero-M4',name,path)
        proof['experiments'][name]=dict(directory=str(path.relative_to(output)),metrics=report['metrics'],
            predictions_sha256=report['predictions_sha256'],fit_receipts_sha256=report['fit_receipts_sha256'])
        atomic(output/'partial.json',proof);remaining(study.study)
    proof.update(complete=True,individual_and_complementarity_complete=True)
    atomic(output/'kernels_zero_mbti.json',proof)
    return proof


def verify(output):
    check_frozen(json.loads((output/'manifest.json').read_text()))
    proof=json.loads((output/'kernels_zero_mbti.json').read_text());study=Study(output);study.current='P03'
    if proof['input_quality_dependency']!=quality_dependency(study.study):raise ProtocolViolation('Accepted P02 exclusion changed')
    private=study.study/'numerical_kernels_zero_mbti_v8'
    components,late,policy=build(study,private,NoNewFits());base=OriginalEnsemble(private/'historical_base',NoNewFits())
    expected={'base'}|set(components)|{'base+'+name+'-'+mode for name in components for mode in ('global','trait')}
    if (not proof['complete'] or len(expected)!=16 or set(proof['experiments'])!=expected
            or proof['input_policy']!=policy or policy['actual_nonzero_M4_entries']
            or proof['raw_MBti_reintroduced'] or proof['external_scores_used_for_selection']
            or proof['actual_tests']['log_sha256']!=file_hash(output/'actual_late_context_tests.log')):
        raise ProtocolViolation('Source-admissible kernel/late contrasts incomplete or changed')
    for rec in proof['experiments'].values():
        path=output/rec['directory']
        if file_hash(path/'sealed_predictions.npy')!=rec['predictions_sha256'] or file_hash(path/'fit_receipts.json')!=rec['fit_receipts_sha256']:
            raise ProtocolViolation('Kernel/late predictions or fit receipts changed')
        verify_predictions(np.load(path/'sealed_predictions.npy'),json.loads((path/'fit_receipts.json').read_text()),study.data['y'],study.data['folds'])
    with study.budget.measured('cpu'):
        fusions=verify_fixed_fusions(study,base,components,private,output,proof['experiments'])
        inner=verify_late_contexts(components,late,study.data['y'],study.data['folds'])
    if fusions['actual_outer_fusions_verified']!=50 or fusions['actual_complete_branch_crossfits_verified']!=300 or inner['actual_late_weight_contexts_verified']!=40 or inner['actual_complete_late_branch_crossfits_verified']!=480:
        raise ProtocolViolation('Complete original fusion crossfits missing')
    atomic(output/'actual_late_context_checks.json',inner)
    before=json.loads((output/'usage_before_kernels.json').read_text());after=json.loads((study.study/'usage.json').read_text())
    if before['created']!=after['created'] or before['limits']!=after['limits']:raise ProtocolViolation('Shared accumulated resource ledger reset')
    if torch.cuda.is_initialized():raise ProtocolViolation('CPU kernel contrast initialized CUDA')
    atomic(output/'usage_after_kernels.json',after)
    proof['actual_verification_summary']=dict(procedures=16,actual_original_outer_predictions_and_masks_checked=80,
        actual_outer_fusions_verified=50,actual_complete_branch_crossfits_verified=300,
        actual_late_weight_contexts_verified=40,actual_complete_late_branch_crossfits_verified=480,
        new_fits_in_verifiers=0,source_quality_exclusion_preserved=True,
        cuda_initialized=False,
        actual_late_checks_sha256=file_hash(output/'actual_late_context_checks.json'),
        shared_usage_after_sha256=file_hash(output/'usage_after_kernels.json'),shared_usage_not_exclusive_experiment_cost=True)
    remaining(study.study);atomic(output/'kernels_zero_mbti.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=(run if args.action=='run' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'],procedures=len(value['experiments']))))
