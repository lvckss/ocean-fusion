"""Original all-block ablations with the accepted zero-M4 source policy.

No new estimator, supervisor, grid or selection policy. Every block removal,
both late modes and both fixed original-ensemble complements are retained.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from experiments.autonomy.run import atomic,check_frozen
from experiments.research.jobs.fixed_fusion import FixedFusion,link_completed
from experiments.research.jobs.kernels import FixedJoint
from experiments.research.jobs.kernels_zero_mbti import quality_dependency,verify_late_contexts
from experiments.research.jobs.retrieval import seed_primitive_cache
from experiments.research.jobs.verify_fusion import NoNewFits,verify_fixed_fusions
from experiments.research.methods import kernel_methods,ridge_candidates,tabular
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study,report_experiment
from experiments.research.protocol import ProtocolViolation,file_hash,array_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining,verify_predictions


def reference(study):
    origin=study/'matched_kernel_zero_mbti_v8';path=origin/'kernels_zero_mbti.json'
    accepted=json.loads((origin/'state.json').read_text()).get('done',{}).get('matched-kernel-late-zero-mbti')
    proof=json.loads(path.read_text())
    if not accepted or accepted['evidence_sha256']!=file_hash(path) or not proof['complete']:
        raise ProtocolViolation('Original matched zero-M4 reference not native accepted')
    return dict(run=str(origin),task='matched-kernel-late-zero-mbti',evidence='kernels_zero_mbti.json',
        evidence_sha256=file_hash(path))


def build(study,private,budget):
    raw=study.corpus_blocks('C0');blocks={n:raw[n] for n in ('words','chars','style')}
    blocks['mbti']=np.zeros_like(raw['M4']);empty=raw['post_counts']==0
    full=kernel_methods(blocks,private/'full-reference',empty,budget)
    late={n:tabular(blocks,ridge_candidates(n,[n]),private/'late'/n,empty,budget) for n in blocks}
    for p in late.values():p.numeric_cache=private/'kernels'
    components={};groups={}
    for dropped in blocks:
        keep=[i for i,name in enumerate(blocks) if name!=dropped]
        reduced={n:v for n,v in blocks.items() if n!=dropped};choices=[]
        for family in ('F1','F2'):
            for candidate in full[family].candidates:
                weights=tuple(candidate.weights[i] for i in keep);total=sum(weights)
                if total>0:
                    choices.append(replace(candidate,name=candidate.name+'-without-'+dropped,
                        blocks=tuple(candidate.blocks[i] for i in keep),weights=tuple(w/total for w in weights)))
        name='kernel-without-'+dropped
        components[name]=tabular(reduced,choices,private/'components'/name,empty,budget)
        components[name].numeric_cache=private/'kernels'
        group={n:p for n,p in late.items() if n!=dropped};local={}
        for mode in ('global','trait'):
            p=FixedJoint(group,private/'late-fusions'/dropped,mode)
            components['late-'+mode+'-without-'+dropped]=p;local['F0-'+mode]=p
        groups[dropped]=(local,group)
    return components,groups,dict(M4_shape=list(blocks['mbti'].shape),M4_sha256=array_hash(blocks['mbti']),
        actual_nonzero_M4_entries=int(np.count_nonzero(blocks['mbti'])))


def run(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    study=Study(output);study.current='P03';dependency=quality_dependency(study.study);parent=reference(study.study)
    private=study.study/'numerical_kernel_ablations_zero_mbti_v8'
    atomic(output/'usage_before_ablations.json',json.loads((study.study/'usage.json').read_text()))
    with study.budget.measured('cpu'):
        seeded=seed_primitive_cache(study.study/'kernel_cache_v4',private/'kernels')
        source=study.cache/'historical_base';target=private/'historical_base'
        for folder in [source]+[p for p in source.rglob('*') if p.is_dir()]:link_completed(folder,target/folder.relative_to(source))
        components,groups,policy=build(study,private,study.budget);base=OriginalEnsemble(target,study.budget)
    suite={'base':base,**components}
    for name,p in components.items():
        for mode in ('global','trait'):suite['base+'+name+'-'+mode]=FixedFusion(base,p,private/'fusions'/name,mode)
    proof=dict(complete=False,scope='all_matched_zero_M4_block_ablations_not_full_adaptive_P03',
        full_reference=parent,input_quality_dependency=dependency,input_policy=policy,
        outer_folds=5,inner_folds=3,test_labels_used=False,external_scores_used_for_selection=False,
        negative_results_retained=True,individual_and_complementarity_complete=False,
        removed_blocks=['words','chars','style','mbti'],every_removal_retained=True,
        late_and_complement_modes_fixed_per_experiment=True,raw_MBTI_reintroduced=False,
        actual_device='cpu',human_validation=False,post_embeddings_regenerated=False,
        original_reduced_candidate_counts={n:len(p.candidates) for n,p in components.items() if hasattr(p,'candidates')},
        seeded_complete_primitive_cache_files=seeded,experiments={})
    for name,p in suite.items():
        path=output/'experiments'/name
        if not (path/'fit_receipts.json').exists():nested_outer(p,study.data['y'],study.data['folds'],path)
        report=report_experiment(study,'matched-kernel-ablations-zero-M4',name,path)
        proof['experiments'][name]=dict(directory=str(path.relative_to(output)),metrics=report['metrics'],
            predictions_sha256=report['predictions_sha256'],fit_receipts_sha256=report['fit_receipts_sha256'])
        atomic(output/'partial.json',proof);remaining(study.study)
    proof.update(complete=True,individual_and_complementarity_complete=True)
    atomic(output/'ablations_zero_mbti.json',proof)
    return proof


def verify(output):
    check_frozen(json.loads((output/'manifest.json').read_text()))
    study=Study(output);study.current='P03';proof=json.loads((output/'ablations_zero_mbti.json').read_text())
    private=study.study/'numerical_kernel_ablations_zero_mbti_v8'
    components,groups,policy=build(study,private,NoNewFits())
    expected={'base'}|set(components)|{'base+'+n+'-'+m for n in components for m in ('global','trait')}
    if (not proof['complete'] or len(expected)!=37 or set(proof['experiments'])!=expected
            or proof['input_quality_dependency']!=quality_dependency(study.study)
            or proof['full_reference']!=reference(study.study) or proof['input_policy']!=policy
            or policy['actual_nonzero_M4_entries'] or proof['raw_MBTI_reintroduced']
            or proof['external_scores_used_for_selection']):
        raise ProtocolViolation('Zero-M4 all-block ablation scope/reference/policy changed')
    for rec in proof['experiments'].values():
        path=output/rec['directory']
        if file_hash(path/'sealed_predictions.npy')!=rec['predictions_sha256'] or file_hash(path/'fit_receipts.json')!=rec['fit_receipts_sha256']:
            raise ProtocolViolation('Block ablation predictions/provenance changed')
        verify_predictions(np.load(path/'sealed_predictions.npy'),json.loads((path/'fit_receipts.json').read_text()),study.data['y'],study.data['folds'])
    base=OriginalEnsemble(private/'historical_base',NoNewFits())
    with study.budget.measured('cpu'):
        fusions=verify_fixed_fusions(study,base,components,private,output,proof['experiments'])
        inner={name:verify_late_contexts(local,group,study.data['y'],study.data['folds']) for name,(local,group) in groups.items()}
    if (fusions['actual_outer_fusions_verified']!=120 or fusions['actual_complete_branch_crossfits_verified']!=720
            or sum(v['actual_late_weight_contexts_verified'] for v in inner.values())!=160
            or sum(v['actual_complete_late_branch_crossfits_verified'] for v in inner.values())!=1440):
        raise ProtocolViolation('All complete ablation fusion contexts must be verified')
    if torch.cuda.is_initialized():raise ProtocolViolation('CPU ablation initialized CUDA')
    atomic(output/'actual_all_late_ablations_checks.json',inner)
    before=json.loads((output/'usage_before_ablations.json').read_text());after=json.loads((study.study/'usage.json').read_text())
    if before['created']!=after['created'] or before['limits']!=after['limits']:raise ProtocolViolation('Original shared ledger reset or limits changed')
    atomic(output/'usage_after_ablations.json',after)
    proof['actual_verification_summary']=dict(procedures=37,actual_outer_prediction_and_mask_checks=185,
        actual_outer_fusions_verified=120,actual_complete_branch_crossfits_verified=720,
        actual_late_weight_contexts_verified=160,actual_complete_late_branch_crossfits_verified=1440,
        new_fits_in_verifiers=0,cuda_initialized=False,all_four_removals_preserved=True,
        actual_late_checks_sha256=file_hash(output/'actual_all_late_ablations_checks.json'),
        shared_usage_after_sha256=file_hash(output/'usage_after_ablations.json'),shared_usage_not_exclusive_experiment_cost=True)
    remaining(study.study);atomic(output/'ablations_zero_mbti.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=(run if args.action=='run' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'],procedures=len(value['experiments']))))
