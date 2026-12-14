"""Original P08 E0 volume control while the LLM-dependent evidence is pending."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.autonomy.run import atomic,check_frozen
from experiments.research.jobs.q1_bfi2 import SharedPointTabular
from experiments.research.jobs.fixed_fusion import FixedFusion,link_completed
from experiments.research.jobs.verify_fusion import NoNewFits,verify_fixed_fusions
from experiments.research.native import OriginalEnsemble,source_identity
from experiments.research.pipeline import Study,report_experiment
from experiments.research.protocol import ROOT,ProtocolViolation,file_hash,array_hash,digest
from experiments.research.methods import ridge_candidates
from experiments.research.tabular import Candidate,nested_outer
from experiments.research.verify import remaining,validate_dataset,verify_predictions


def input_block(study):
    folder=study.study/'features/C0'
    manifest=json.loads((folder/'manifest.json').read_text())
    for name in ('volume','post_counts'):
        if file_hash(folder/(name+'.npy'))!=manifest['files'][name]:
            raise ProtocolViolation('Original C0 volume/count features changed')
    binding=json.loads((folder/'binding.json').read_text())
    if binding['authors']!=digest(study.names):
        raise ProtocolViolation('Original C0 author order changed')
    with (ROOT/'data/features_v3/post_embeddings/inputs/authors.csv').open() as stream:
        authors=list(csv.DictReader(stream))
    counts=np.load(folder/'post_counts.npy');volume=np.load(folder/'volume.npy')
    if ([a['username'] for a in authors]!=study.names
            or not np.array_equal(counts,np.asarray([int(a['clean_posts']) for a in authors]))
            or not np.array_equal(volume,np.c_[np.log1p(counts),counts>0])):
        raise ProtocolViolation('Original E0 counts, nonempty flags or author order differ')
    return {'E0':volume},counts==0


def build_component(study,private,blocks,empty,budget):
    choices=ridge_candidates('E0',['E0'])
    choices.extend(Candidate(f'E0-catboost-{j}',('E0',),algorithm='catboost',
        catboost=tuple(sorted(c.items()))) for j,c in enumerate(study.spec['grids']['catboost']))
    component=SharedPointTabular(blocks,choices,private/'E0',private/'point',budget=budget,
        empty=empty,source={**source_identity(),'volume_job_sha256':file_hash(__file__)})
    component.numeric_cache=private/'kernels'
    return component


def run(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    study=Study(output);study.current='P08';private=study.study/'numerical_evidence_volume_v6'
    atomic(output/'usage_before_E0.json',json.loads((study.study/'usage.json').read_text()))
    blocks,empty=input_block(study);component=build_component(study,private,blocks,empty,study.budget)
    source=study.cache/'historical_base';target=private/'historical_base'
    for folder in [source]+[p for p in source.rglob('*') if p.is_dir()]:link_completed(folder,target/folder.relative_to(source))
    base=OriginalEnsemble(target,study.budget)
    suite={'base':base,'E0':component,**{'base+E0-'+m:FixedFusion(base,component,private/'fusions/E0',m) for m in ('global','trait')}}
    proof=dict(complete=False,scope='preregistered_E0_control_not_full_P08_psychological_evidence',
        configurations=len(component.candidates),outer_folds=5,inner_folds=3,
        original_volume_sha256=array_hash(blocks['E0']),component_identity=component.identity,
        teacher_features_used=False,LLM_generation=False,post_embeddings_regenerated=False,
        test_labels_used=False,test_feature_distribution_used_for_fitting=False,
        external_scores_used_for_selection=False,negative_results_retained=True,
        individual_and_complementarity_complete=False,experiments={})
    for name,p in suite.items():
        path=output/'experiments'/name
        if not (path/'fit_receipts.json').exists():nested_outer(p,study.data['y'],study.data['folds'],path)
        report=report_experiment(study,'P08-independent-E0-volume',name,path)
        proof['experiments'][name]=dict(directory=str(path.relative_to(output)),metrics=report['metrics'],
            predictions_sha256=report['predictions_sha256'],fit_receipts_sha256=report['fit_receipts_sha256'])
        atomic(output/'partial.json',proof)
    proof.update(complete=True,individual_and_complementarity_complete=True)
    atomic(output/'evidence_volume.json',proof);return proof


def verify(output):
    check_frozen(json.loads((output/'manifest.json').read_text()))
    study=Study(output);study.current='P08';private=study.study/'numerical_evidence_volume_v6'
    proof=json.loads((output/'evidence_volume.json').read_text());blocks,empty=input_block(study)
    component=build_component(study,private,blocks,empty,NoNewFits())
    if (not proof['complete'] or set(proof['experiments'])!={'base','E0','base+E0-global','base+E0-trait'}
            or component.identity!=proof['component_identity']
            or array_hash(blocks['E0'])!=proof['original_volume_sha256']
            or proof['external_scores_used_for_selection']):
        raise ProtocolViolation('Original E0 comparison incomplete or changed')
    data=validate_dataset()
    for rec in proof['experiments'].values():
        path=output/rec['directory']
        if file_hash(path/'sealed_predictions.npy')!=rec['predictions_sha256'] or file_hash(path/'fit_receipts.json')!=rec['fit_receipts_sha256']:
            raise ProtocolViolation('E0 predictions or provenance changed')
        verify_predictions(np.load(path/'sealed_predictions.npy'),
            json.loads((path/'fit_receipts.json').read_text()),data['y'],data['folds'])
    base=OriginalEnsemble(private/'historical_base',NoNewFits())
    with study.budget.measured('cpu'):
        fusion=verify_fixed_fusions(study,base,{'E0':component},private,output,proof['experiments'])
    before=json.loads((output/'usage_before_E0.json').read_text());after=json.loads((output.parent/'usage.json').read_text())
    if before['created']!=after['created'] or before['limits']!=after['limits']:
        raise ProtocolViolation('Original E0 resource ledger reset or limits changed')
    atomic(output/'usage_after_E0.json',after)
    proof['actual_verification_summary']=dict(procedures_verified=4,actual_original_outer_predictions_and_masks_checked=20,
        actual_outer_fusions_verified=fusion['actual_outer_fusions_verified'],
        actual_complete_branch_crossfits_verified=fusion['actual_complete_branch_crossfits_verified'],
        no_new_regressor_fits_in_verifier=True,no_LLM_or_encoder_calls=True,
        observed_targets=int(np.isfinite(data['y']).sum()),
        actual_shared_global_spending=after['spent'],actual_shared_P08_spending=after['phase_spent']['P08'],
        shared_ledger_not_isolated_experiment_cost=True,
        before_sha256=file_hash(output/'usage_before_E0.json'),after_sha256=file_hash(output/'usage_after_E0.json'))
    remaining(output.parent);atomic(output/'evidence_volume.json',proof);return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=(run if args.action=='run' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'],procedures=len(value['experiments']))))
