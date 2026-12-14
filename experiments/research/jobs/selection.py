"""Run three preregistered R3 views while the pooling fusion runs independently."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.autonomy.run import atomic,check_frozen
from experiments.research.protocol import ROOT,ProtocolViolation,file_hash,array_hash,validate_dataset
from experiments.research.pipeline import Study,report_experiment
from experiments.research.methods import tabular,ridge_candidates
from experiments.research.tabular import nested_outer
from experiments.research.auxiliary import DocumentView
from experiments.research.features import statistical_pooling
from experiments.research.selection import PostSelector,selected_moments
from experiments.research.verify import verify_predictions,remaining


def run(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    parent=output.parent/'autonomous_compute_v4_entry';entry=parent/'phases/P00/receipt.json'
    accepted=json.loads((parent/'state.json').read_text())['done']['p00']
    if accepted['evidence_sha256']!=file_hash(entry):raise ProtocolViolation('Original nested/leakage entry receipt changed')
    study=Study(output);study.current='P07';selector=PostSelector(study.bag('mpnet'));queries,domains=study.queries()
    rows=[selector.select(a,'R3',32,queries,domains) for a in range(len(study.names))];key='R3-32';components={}
    for encoder in ('mpnet','luar'):
        bag=study.bag(encoder)
        with study.budget.measured('cpu'):mean,second,counts=selected_moments(bag,rows)
        blocks=statistical_pooling(mean,second,counts)
        components[key+'-'+encoder]=tabular(blocks,ridge_candidates(key,['S2']),study.cache/'P07'/key/encoder,counts==0,study.budget)
    docs=[' \n '.join(selector.corpus.texts(r)) for r in rows]
    blocks={kind:DocumentView(docs,kind) for kind in ('words','chars')}
    components[key+'-tfidf']=tabular(blocks,ridge_candidates(key,list(blocks)),study.cache/'P07'/key/'tfidf',np.asarray([len(r)==0 for r in rows]),study.budget)
    selector.close()
    proof={'complete':False,'scope':'three_preregistered_individual_R3_views_not_full_P07_or_complementarity',
        'outer_folds':5,'inner_folds':3,'observed_targets':6404,'missing_targets':36,
        'folds_sha256':array_hash(study.data['folds']),'mask_sha256':array_hash(np.isfinite(study.data['y'])),
        'entry_receipt_sha256':file_hash(entry),'entry_native_accepted':True,'test_labels_used':False,
        'post_embeddings_regenerated':False,'LLM_responses_required':False,'external_scores_used_for_selection':False,
        'complementarity_remains_queued_in_parent_contract':True,'experiments':{}}
    for name,p in components.items():
        target=output/'experiments'/name
        if not (target/'fit_receipts.json').exists():nested_outer(p,study.data['y'],study.data['folds'],target)
        score=report_experiment(study,'independent-P07-individuals',name,target)
        proof['experiments'][name]={'metrics':score['metrics'],'directory':str(target.relative_to(output)),
                                   'predictions_sha256':score['predictions_sha256'],'fit_receipts_sha256':score['fit_receipts_sha256']}
        atomic(output/'partial.json',proof)
    proof['complete']=True;atomic(output/'selection.json',proof);return proof


def verify(output):
    proof=json.loads((output/'selection.json').read_text());data=validate_dataset();remaining(output.parent)
    if set(proof['experiments'])!={'R3-32-mpnet','R3-32-luar','R3-32-tfidf'} or not proof['complete'] or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Independent selection experiment incomplete or improperly selected')
    for rec in proof['experiments'].values():
        target=output/rec['directory']
        if file_hash(target/'sealed_predictions.npy')!=rec['predictions_sha256'] or file_hash(target/'fit_receipts.json')!=rec['fit_receipts_sha256']:
            raise ProtocolViolation('Selection predictions or proof changed')
        verify_predictions(np.load(target/'sealed_predictions.npy'),json.loads((target/'fit_receipts.json').read_text()),data['y'],data['folds'])
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','verify']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=(run if a.action=='run' else verify)(a.output.resolve());print(json.dumps({'complete':v['complete'],'scope':v['scope']}))
