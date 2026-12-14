"""Label-free input inspection; never a model-fit or cache-equivalence certificate."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from experiments.autonomy.run import atomic,check_frozen
from experiments.research.protocol import ROOT,digest,file_hash,ProtocolViolation
from experiments.research.questionnaires import parse_response,answer_features
from experiments.research.generation import Fragment,questionnaire_messages
from experiments.research.diagnostics.questionnaire_pilot import inventory


def inspect(run):
    run=Path(run).resolve();study=run.parent
    check_frozen(json.loads((run/'manifest.json').read_text()))
    calls=json.loads((run/'calls.json').read_text());contexts=json.loads((run/'contexts.json').read_text())
    inventories=inventory(study)
    completed=[author for author in contexts if all(author+'/'+inv.name in calls for inv in inventories)]
    if not completed:raise ProtocolViolation('No complete pilot author available for input inspection')
    result={'scope':'partial_pilot_inputs_only_no_model_or_population_transform_fit',
            'time':time.time(),'complete_training_authors_observed':len(completed),
            'pilot_expected_authors':32,'real_target_labels_accessed':False,'models_trained':0,
            'fitted_scalers_or_imputers':False,'external_scores_computed':False,
            'whole_study_feature_equivalence_certified':False,'candidate_collapsing_authorized':False,
            'numerical_resume_authorized':False,'inventories':{},'cache_hashes':{},'source_sha256':file_hash(__file__)}
    for inv in inventories:
        rows=[]
        for author in completed:
            context=contexts[author];fragments=[Fragment(context['author_id'],f['post_id'],f['body_sha256'],
                                       f['fragment_start'],f['fragment_text']) for f in context['fragments']]
            record=calls[author+'/'+inv.name];path=run/record['cache']
            if file_hash(path)!=record['cache_sha256']:raise ProtocolViolation('Pilot generation cache changed')
            saved=json.loads(path.read_text());signature=saved['signature']
            if path.stem!=digest(signature) or signature['inventory']!=inv.identity:
                raise ProtocolViolation('Response signature/inventory mismatch')
            if signature['messages']!=questionnaire_messages(inv,fragments):raise ProtocolViolation('Pilot context changed')
            rows.append(parse_response(saved['raw'],inv,{f.post_id for f in fragments}))
            result['cache_hashes'][record['cache']]=record['cache_sha256']
        answers=np.asarray(rows);finite=np.isfinite(answers)
        nonconstant=sum(len(np.unique(col[np.isfinite(col)]))>1 for col in answers.T)
        row_ids={digest([None if not np.isfinite(x) else int(x) for x in row]) for row in answers}
        facts={'items':len(inv.items),'finite_items':int(finite.sum()),'missing_items':int((~finite).sum()),
               'distinct_response_vectors_observed':len(row_ids),'item_columns_varying_across_observed_authors':int(nonconstant),
               'raw_feature_dimension':answer_features(answers,inv).shape[1]}
        if inv.name!='rome-mbti60':
            aggregate=answer_features(answers,inv,True);base_dim=facts['raw_feature_dimension']
            extra=aggregate[:,base_dim:]
            facts['aggregate_feature_dimension']=aggregate.shape[1]
            facts['added_aggregate_columns_varying']=sum(len(np.unique(col[np.isfinite(col)]))>1 for col in extra.T)
        result['inventories'][inv.name]=facts
    atomic(study/'feasibility/pilot_input_variation.json',result)
    print(json.dumps({key:result[key] for key in ('complete_training_authors_observed','inventories','candidate_collapsing_authorized')},ensure_ascii=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    inspect(p.parse_args().run)
