"""Preregistered 32-author, label-free Q1 resource pilot; no regressors or MoE.

This technical preparation cannot accept Q1, override the fit-budget stop, or
replace its full 200-item quality audit. All generation caches are reusable
only under their original exact model/inventory/prompt/fragment signatures.
"""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from bigfive.mil import BagStore
from experiments.autonomy.run import atomic
from experiments.research.protocol import (ROOT,SPEC,Budget,ProtocolViolation,DependencyBlocked,
                                          file_hash,digest)
from experiments.research.questionnaires import Inventory,parse_response
from experiments.research.generation import FrozenGenerator,Fragment,questionnaire_messages
from experiments.research.selection import encode_items,PostSelector
from experiments.research.contexts import pack
from experiments.research.verify import remaining


def inventory(study):
    return [Inventory(**json.loads((study/'inputs'/(name+'.json')).read_text()))
            for name in ('rome-mbti60','ipip50','bfi2-60')]


def authors():
    path=ROOT/'data/features_v3/post_embeddings/inputs/authors.csv'
    with path.open() as stream:
        reader=csv.DictReader(stream)
        if set(reader.fieldnames)&{'agreeableness','openness','conscientiousness','extraversion','neuroticism'}:
            raise ProtocolViolation('Pilot author reader must contain no target columns')
        rows=list(reader)
    if len(rows)!=1611 or [i for i,r in enumerate(rows) if r['split']=='train']!=list(range(1288)):
        raise ProtocolViolation('Original train-only author identities changed')
    selected=sorted(range(1288),key=lambda a:hashlib.sha256(('pilot:'+rows[a]['username']).encode()).hexdigest())[:32]
    return rows,selected


def asset_check():
    directory=ROOT/'data/models/research/qwen3_1_7b'
    source=json.loads((directory/'source.json').read_text());spec=json.loads(SPEC.read_text())
    if source['repo']!=spec['grids']['llm_checkpoint'] or source['revision']!=spec['grids']['llm_revision']:
        raise ProtocolViolation('Pilot generator identity differs from preregistration')
    for name,sha in source['files'].items():
        if file_hash(directory/name)!=sha:raise ProtocolViolation('Pilot generator asset changed')
    return source


def pilot(output,study):
    import torch
    output.mkdir(parents=True,exist_ok=True);source=asset_check();invs=inventory(study)
    roster,selected=authors();progress_path=output/'calls.json'
    calls=json.loads(progress_path.read_text()) if progress_path.exists() else {}
    bag=BagStore(ROOT/'data/features_v3/post_embeddings','mpnet',
                 ROOT/'experiments/results/semantic_mil_v1/author_moments/mpnet')
    with Budget(study,phase='P07').measured('cuda'):
        queries,ordered=encode_items([invs[1]],study/'items50')
    gc.collect();torch.cuda.empty_cache()
    selector=PostSelector(bag);budget=Budget(study,phase='P09');start=time.monotonic()
    contexts={};total_costs=[];counts={i.name:[] for i in invs};elapsed_calls=[]
    with budget.measured('cuda'):
        backend=FrozenGenerator(ROOT/'data/models/research/qwen3_1_7b',source['revision'],output/'cache',budget)
        for author in selected:
            remaining(study)
            rows=selector.select(author,'R3',32,queries,np.asarray(invs[1].domains))
            fragments,cap,length=pack(selector,author,rows,backend.tokenizer,inventories=invs)
            ident=fragments[0].author_id if fragments else 'empty-author-'+str(author)
            contexts[str(author)]={'author_id':ident,'rows':rows.tolist(),'post_token_cap_used':cap,
                                  'maximum_total_prompt_tokens':length,'fragments':[f.payload() for f in fragments]}
            for inv in invs:
                key=str(author)+'/'+inv.name;tick=time.monotonic()
                saved=backend.answer(inv,fragments)
                signature_key=digest(saved['signature']);cache=output/'cache'/(signature_key+'.json')
                answers=parse_response(saved['raw'],inv,{f.post_id for f in fragments})
                if key not in calls:
                    calls[key]={'cache':str(cache.relative_to(output)),'cache_sha256':file_hash(cache),
                                'elapsed_seconds_first_observation':time.monotonic()-tick,
                                'finite_items':int(np.isfinite(answers).sum()),'items':len(inv.items)}
                    atomic(progress_path,calls)
                elif calls[key]['cache_sha256']!=file_hash(cache):
                    raise ProtocolViolation('Pilot response cache changed on resume')
                costs=saved['attempts'];total_costs.extend(costs);counts[inv.name].append(calls[key]['finite_items'])
                elapsed_calls.append(calls[key]['elapsed_seconds_first_observation'])
                atomic(output/'progress.json',{'authors_completed':len(contexts),'responses_completed':len(calls),
                    'authors_expected':32,'responses_expected':96,'last_author':author,'last_inventory':inv.name,
                    'target_labels_read':False,'regressors_trained':0})
            atomic(output/'contexts.json',contexts)
    del backend;gc.collect();torch.cuda.empty_cache();selector.close()
    if len(calls)!=96 or len(contexts)!=32:raise DependencyBlocked('Technical questionnaire pilot incomplete')
    input_tokens=sum(c['input_tokens'] for c in total_costs);output_tokens=sum(c['output_tokens'] for c in total_costs)
    phase=next(p['budget'] for p in json.loads(SPEC.read_text())['phases'] if p['id']=='P09')
    projection={'input_tokens':input_tokens*1611/32,'output_tokens':output_tokens*1611/32,
                'generation_gpu_hours':sum(elapsed_calls)*1611/32/3600}
    proof={'complete':True,'scope':'technical_32_training_authors_only_no_scientific_phase_acceptance',
        'sampled_author_indices':selected,'authors':32,'questionnaires':3,'actual_responses':96,
        'labels_used':False,'test_authors_used':False,'regressors_trained':0,'neural_ROME_implemented':False,
        'Q1_comparison_accepted':False,'human_validation':False,'full_quality_audit_complete':False,
        'schema_valid':True,'same_fragments_across_inventories':True,'post_encoder_inferences':0,
        'item_encoder_manifest_sha256':file_hash(study/'items50/manifest.json'),
        'actual_token_cost':{'input':input_tokens,'output':output_tokens},
        'observed_item_coverage':{name:{'finite_items':sum(values),'authors_without_answers':sum(n==0 for n in values),
                                      'minimum':min(values),'maximum':max(values)} for name,values in counts.items()},
        'projected_all_1611_authors':projection,'projection_is_estimate_not_a_guaranteed_lower_bound':True,
        'fits_budget_stop_still_in_force':True,'fits_budget_changed':False,
        'P09_input_projection_within_original_phase_cap':projection['input_tokens']<=phase['llm_input_tokens'],
        'P09_output_projection_within_original_phase_cap':projection['output_tokens']<=phase['llm_output_tokens'],
        'source_sha256':file_hash(__file__),'generator_manifest_sha256':file_hash(ROOT/'data/models/research/qwen3_1_7b/source.json'),
        'contexts_sha256':file_hash(output/'contexts.json'),'calls_sha256':file_hash(progress_path),
        'elapsed_seconds_this_execution':time.monotonic()-start,'remaining':remaining(study)}
    atomic(output/'pilot.json',proof);return proof


def verify(output,study):
    proof=json.loads((output/'pilot.json').read_text());roster,selected=authors();invs={i.name:i for i in inventory(study)}
    if proof['sampled_author_indices']!=selected or proof['source_sha256']!=file_hash(__file__):
        raise ProtocolViolation('Pilot sample/source changed')
    for field,name in [('contexts_sha256','contexts.json'),('calls_sha256','calls.json')]:
        if proof[field]!=file_hash(output/name):raise ProtocolViolation('Pilot evidence changed')
    source=asset_check();contexts=json.loads((output/'contexts.json').read_text());calls=json.loads((output/'calls.json').read_text())
    from bigfive.post_embeddings import PostCorpus
    corpus=PostCorpus(ROOT/'data/features_v3/post_embeddings/inputs')
    index=np.load(ROOT/'data/features_v3/post_embeddings/inputs/post_index.npy',mmap_mode='r')
    checked=0;callbacks=0
    for author in selected:
        context=contexts[str(author)]
        expected_author=('author-'+hashlib.sha256(roster[author]['username'].encode()).hexdigest()[:16]
                         if context['fragments'] else 'empty-author-'+str(author))
        if context['author_id']!=expected_author:raise ProtocolViolation('Pilot opaque author identity changed')
        if context['maximum_total_prompt_tokens']>4096 or context['post_token_cap_used']>2048:
            raise ProtocolViolation('Pilot token cap changed')
        mapping={int(index[row]['source_post_id']):body for row,body in zip(context['rows'],corpus.texts(context['rows']))}
        if any(int(index[row]['author_index'])!=author for row in context['rows']):raise ProtocolViolation('Cross-author pilot context')
        fragments=[]
        for f in context['fragments']:
            body=mapping[f['post_id']];start=f['fragment_start'];text=f['fragment_text']
            if hashlib.sha256(body.encode()).hexdigest()!=f['body_sha256'] or body[start:start+len(text)]!=text:
                raise ProtocolViolation('Pilot fragment does not match the original body/offset')
            fragments.append(Fragment(context['author_id'],f['post_id'],f['body_sha256'],start,text))
        for name,inv in invs.items():
            call=calls[str(author)+'/'+name];path=output/call['cache']
            if file_hash(path)!=call['cache_sha256']:raise ProtocolViolation('Pilot cached generation changed')
            saved=json.loads(path.read_text());sig=saved['signature']
            if path.stem!=digest(sig) or sig['inventory']!=inv.identity or sig['source']!=source:
                raise ProtocolViolation('Pilot response model/inventory/signature mismatch')
            if sig['messages']!=questionnaire_messages(inv,fragments):raise ProtocolViolation('Pilot prompt or context changed')
            if sig['do_sample'] or sig['enable_thinking'] or sig['max_new_tokens']!=1024:
                raise ProtocolViolation('Pilot decoding settings changed')
            parse_response(saved['raw'],inv,{f.post_id for f in fragments})
            if not 1<=len(saved['attempts'])<=2:raise ProtocolViolation('Unbounded pilot format retries')
            count=sum(c['structured_callback_calls'] for c in saved['attempts'])
            if count<=0:raise ProtocolViolation('No actual structured decoder trace')
            callbacks+=count;checked+=1
    corpus.close()
    if checked!=96 or len(contexts)!=32 or not proof['complete'] or proof['Q1_comparison_accepted']:
        raise ProtocolViolation('Incomplete pilot or overclaimed scientific acceptance')
    remaining(study)
    # Explicit verifier counts are included in a separate reviewable receipt.
    receipt={**proof,'actual_outputs_verified':checked,'positive_decoder_callbacks_verified':callbacks,
             'exact_source_fragments_verified':True,'target_labels_read':False,'scientific_phase_accepted':False}
    atomic(output/'verification.json',receipt);return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['pilot','verify']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1');a=p.parse_args()
    result=(pilot if a.action=='pilot' else verify)(a.output.resolve(),a.study.resolve())
    print(json.dumps({k:result[k] for k in ('complete','scope','actual_responses','regressors_trained')},ensure_ascii=False))

if __name__=='__main__':main()
