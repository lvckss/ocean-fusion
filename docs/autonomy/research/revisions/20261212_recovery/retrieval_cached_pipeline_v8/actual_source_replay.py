"""One-off exact cached-context replay; no target values or predictor calls."""
import gc
import json
from pathlib import Path
import time
import joblib
import numpy as np
from sklearn.model_selection import KFold
from experiments.autonomy.run import atomic
from experiments.research.jobs.retrieval_cached_study import CachedRetrievalStudy,accepted_features
from experiments.research.jobs.retrieval_features import accepted_selections,KEYS
from experiments.research.jobs.count_documents import CountDocumentView
from experiments.research.features import statistical_pooling
from experiments.research.methods import ridge_candidates
from experiments.research.protocol import ROOT,Budget,digest,file_hash

s=ROOT/'experiments/results/research_bigfive_v1'
with Budget(s,phase='P07').measured('cpu'):
 origin,features,dependency=accepted_features(s)
 source,prior,_=accepted_selections(s)
 study=CachedRetrievalStudy.__new__(CachedRetrievalStudy)
 study.study=s;study.run=origin;study.cache=s/'numerical_cache_v3';study.current='P07'
 records=[]
 for key in KEYS:
  folder=origin/'views'/key;view=features['views'][key]
  documents=json.loads((folder/'documents.json').read_text())
  counts=np.load(folder/'mpnet-counts.npy');empty=counts==0
  procedures={}
  for encoder in ('mpnet','luar'):
   mean=np.load(folder/(encoder+'-means.npy'));second=np.load(folder/(encoder+'-seconds.npy'))
   blocks=statistical_pooling(mean,second,counts)
   procedures[encoder]=study._retrieval_component(blocks,ridge_candidates(key,['S2']),
       key+'-'+encoder,empty,expected=view['semantic_components'][encoder])
  blocks={kind:CountDocumentView(documents,kind,folder/'counts'/kind) for kind in ('words','chars')}
  procedures['tfidf']=study._retrieval_component(blocks,ridge_candidates(key,['words','chars']),
       key+'-tfidf',empty,expected=view['text_component_identity'])
  for encoder,p in procedures.items():
   name=key+'-'+encoder;old=source/prior['experiments'][name]['directory']
   receipt=json.loads((old/'fit_receipts.json').read_text());assert receipt['procedure']==p.identity
   outer_predictions=np.load(old/'sealed_predictions.npy')
   def load(audit,valid,seed):
    signature=digest(dict(procedure=p.identity,kind='selected',**audit,predict_ids=list(map(int,valid)),seed=int(seed)))
    path=p.cache/(signature+'.joblib');payload=joblib.load(path);assert payload['signature']==signature
    result=payload['result'];assert result['fit_audit']==audit
    assignment=np.full(len(audit['fit_ids']),-1)
    for i,(_,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(audit['fit_ids'])):assignment[heldout]=i
    np.testing.assert_array_equal(result['meta_folds'],assignment)
    records.append(dict(component=name,cache=str(path),sha256=file_hash(path),
        fit_authors=len(audit['fit_ids']),valid_authors=len(valid),seed=int(seed),
        original_fit_target_and_mask_hashes_preserved=True,no_new_fit_or_inference=True))
    return result
   for fold in receipt['folds']:
    fit=np.asarray(fold['train_ids']);valid=np.asarray(fold['valid_ids']);seed=20261125+fold['outer_fold']+1
    audit=fold['fit_audit'];result=load(audit,valid,seed)
    np.testing.assert_array_equal(result['predictions'],outer_predictions[valid])
    for i,(inside,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(fit)):
     child_ids=fit[inside].tolist()
     child=next(a for a in result['calibration_provenance'] if a['fit_ids']==child_ids)
     load(child,fit[heldout],seed+1000+i+1)
  del procedures,blocks,documents;gc.collect()
 assert len(records)==360
 proof=dict(created=time.time(),scope='actual_18selected_components_all20_original_contexts_each_not_new_predictive_experiment',
     native_feature_dependency=dependency,actual_selected_component_identities_checked=18,
     actual_cached_selected_contexts_replayed=360,actual_outer_prediction_arrays_bitexact=90,
     original_inner_folds_checked=3,original_outer_folds_checked=5,
     current_target_values_read=False,test_labels_available=False,predictor_training_or_inference_calls=0,
     note='Requests use original accepted fit audit hashes, IDs and seeds. Real learner requests still derive their own target/mask hashes; no target values were loaded here.',
     source_sha256=file_hash(__file__),checks=records)
 atomic(Path(__file__).parent/'actual_all18_cached_source_replay.json',proof)
 print(json.dumps({k:v for k,v in proof.items() if k!='checks'}))
