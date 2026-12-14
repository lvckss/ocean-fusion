"""Fixed global/trait late-fusion contrasts, with genuine nested evaluation.

Each procedure crossfits its fully tuned branches on the training authors to
learn weights, then predicts the external fold. No internal promotion score or
mode search is reported from weight-training rows: both modes are separate
fixed procedures. Adaptive promotion remains a separate running experiment.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.autonomy.run import atomic,check_frozen
from experiments.research.protocol import ROOT,digest,file_hash,ProtocolViolation
from experiments.research.pipeline import Study,report_experiment
from experiments.research.native import OriginalEnsemble
from experiments.research.features import statistical_pooling
from experiments.research.methods import tabular,ridge_candidates
from experiments.research.tabular import StackProcedure,nested_outer
from experiments.research.verify import remaining,validate_dataset,verify_predictions


def link_completed(source,destination):
    destination.mkdir(parents=True,exist_ok=True)
    if source.is_dir():
        for path in source.glob('*.joblib'):
            target=destination/path.name
            if not target.exists():target.symlink_to(path.resolve())


class FixedFusion:
    def __init__(self,base,extra,cache,mode):
        self.stack=StackProcedure(base,extra,cache);self.mode=mode
        self.identity=digest({'kind':'fixed_late_no_promotion','stack':self.stack.identity,'mode':mode,'source':file_hash(__file__)})
    def predict(self,targets,valid,seed):
        return {**self.stack._fit(targets,valid,seed,self.mode),'extra_included':True,'fixed_mode':self.mode,
                'promotion_or_mode_selection_performed':False}


def run(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    study=Study(output);study.current='P06';original=study.cache;private=study.study/'numerical_fixed_modes_v5'
    # Private write namespaces prevent races with the ongoing adaptive fit.
    # Completed files are immutable and can be linked with their exact keys.
    link_completed(original/'historical_base',private/'historical_base')
    base=OriginalEnsemble(private/'historical_base',study.budget)
    bag=study.bag('luar');blocks=statistical_pooling(bag.means,bag.seconds,bag.counts);methods={}
    for form in ('S0','S1','S2','S3'):
        path=private/form;link_completed(original/'P06'/(form+'-ridge'),path)
        procedure=tabular(blocks,ridge_candidates(form,[form]),path,bag.counts==0,study.budget)
        procedure.numeric_cache=private/'kernel_cache'
        methods[form]=procedure
    for kind in ('blocks','grids'):link_completed(study.study/'kernel_cache_v4'/kind,private/'kernel_cache'/kind)
    suite={'base':base}
    for form,procedure in methods.items():
        for mode in ('global','trait'):suite['base+'+form+'-'+mode]=FixedFusion(base,procedure,private/'fusions'/form,mode)
    proof={'complete':False,'scope':'fixed_mode_late_fusion_nested_contrasts_not_adaptive_winner_selection',
        'outer_folds':5,'inner_folds':3,'test_labels_used':False,'external_scores_used_for_selection':False,
        'mode_is_fixed_per_experiment':True,'weights_fit_from_crossfitted_training_branch_predictions':True,
        'no_promotion_on_weight_training_rows':True,'adaptive_procedure_not_replaced':True,'experiments':{}}
    for name,p in suite.items():
        target=output/'experiments'/name
        if not (target/'fit_receipts.json').exists():nested_outer(p,study.data['y'],study.data['folds'],target)
        rec=report_experiment(study,'fixed-mode-P06',name,target)
        proof['experiments'][name]={'directory':str(target.relative_to(output)),'metrics':rec['metrics'],
                                   'predictions_sha256':rec['predictions_sha256'],'fit_receipts_sha256':rec['fit_receipts_sha256']}
        atomic(output/'partial.json',proof)
    proof['complete']=True;atomic(output/'fixed_fusion.json',proof);return proof


def verify(output):
    proof=json.loads((output/'fixed_fusion.json').read_text());data=validate_dataset();remaining(output.parent)
    expected={'base'}|{'base+'+s+'-'+m for s in ('S0','S1','S2','S3') for m in ('global','trait')}
    if not proof['complete'] or set(proof['experiments'])!=expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Fixed-fusion comparison incomplete or externally selected')
    for rec in proof['experiments'].values():
        folder=output/rec['directory']
        if file_hash(folder/'sealed_predictions.npy')!=rec['predictions_sha256']:raise ProtocolViolation('Prediction changed')
        verify_predictions(np.load(folder/'sealed_predictions.npy'),json.loads((folder/'fit_receipts.json').read_text()),data['y'],data['folds'])
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','verify']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=(run if a.action=='run' else verify)(a.output.resolve());print(json.dumps({'complete':v['complete'],'scope':v['scope']}))
