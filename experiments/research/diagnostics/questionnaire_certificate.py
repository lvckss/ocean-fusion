"""Exhaustive certificate of existing pilot outputs; never regenerates them."""
import argparse
import json
from pathlib import Path
import shutil
import time
import hashlib

from experiments.autonomy.run import atomic
from experiments.research.protocol import ROOT,SPEC,Budget,ProtocolViolation,file_hash,digest
from experiments.research.generation import Fragment,questionnaire_messages,_prompt_block
from experiments.research.questionnaires import parse_response
from experiments.research.diagnostics.questionnaire_pilot import inventory,verify as verify_pilot,asset_check


def certificate(output,study):
    from transformers import AutoTokenizer
    source=study/'questionnaire_resource_pilot_v3_corrected'
    if json.loads((source/'state.json').read_text())['status']!='blocked':
        raise ProtocolViolation('Expected preserved terminal pilot evidence veto')
    output.mkdir(parents=True,exist_ok=True)
    with Budget(study,phase='P00').measured('cpu'):
        stage=output/'source_verification';stage.mkdir(exist_ok=True)
        for name in ('pilot.json','calls.json','contexts.json'):shutil.copy2(source/name,stage/name)
        if not (stage/'cache').exists():(stage/'cache').symlink_to((source/'cache').resolve(),target_is_directory=True)
        original=verify_pilot(stage,study)  # Writes only into the new certificate run.
        model=asset_check();tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/research/qwen3_1_7b',local_files_only=True)
        calls=json.loads((source/'calls.json').read_text());contexts=json.loads((source/'contexts.json').read_text())
        invs={i.name:i for i in inventory(study)};checks={};input_tokens=output_tokens=0;negative_controls=0;negative_records=[]
        author_checks={}
        for author,context in contexts.items():
            author_checks[author]={'author_index':int(author),'author_id':context['author_id'],'split':'train',
                'source_body_offsets_and_author_verified':True,'same_fragments_for_all_three_inventories':True,
                'fragment_context_sha256':digest(context['fragments']),
                'fragment_record_columns':['post_id','body_sha256','start','end','fragment_text_sha256'],
                'fragment_records':[[f['post_id'],f['body_sha256'],f['fragment_start'],f['fragment_start']+len(f['fragment_text']),
                                     hashlib.sha256(f['fragment_text'].encode()).hexdigest()] for f in context['fragments']]}
        for key,call in calls.items():
            author,name=key.split('/');context=contexts[author];inv=invs[name]
            fragments=[Fragment(context['author_id'],f['post_id'],f['body_sha256'],f['fragment_start'],f['fragment_text']) for f in context['fragments']]
            path=source/call['cache'];saved=json.loads(path.read_text());sig=saved['signature'];messages=questionnaire_messages(inv,fragments)
            if (file_hash(path)!=call['cache_sha256'] or path.stem!=digest(sig)
                    or sig['source']!=model or sig['messages']!=messages or sig['inventory']!=inv.identity
                    or sig['decoder']!='questionnaire-json-v1'
                    or sig['decoder_source_sha256']!=file_hash(ROOT/'experiments/research/structured.py')):
                raise ProtocolViolation('Pilot model/prompt/inventory/decoder mismatch')
            parse_response(saved['raw'],inv,{f.post_id for f in fragments})
            if not 1<=len(saved['attempts'])<=2:raise ProtocolViolation('Unbounded retry count')
            attempts=[]
            for attempt_index,attempt in enumerate(saved['attempts']):
                actual_messages=messages if attempt_index==0 else messages+[{'role':'user','content':_prompt_block('## Reintentos y controles',0)}]
                ids=tokenizer.apply_chat_template(actual_messages,tokenize=True,add_generation_prompt=True,
                                                  enable_thinking=False,return_dict=False)
                if (len(ids)!=attempt['input_tokens'] or len(ids)>4096
                        or not 1<=attempt['output_tokens']<=1024
                        or attempt['structured_callback_calls']<=0 or attempt['structured_maximum_tokens']>1024):
                    raise ProtocolViolation('Actual token count/callback/output cap violated')
                input_tokens+=len(ids);output_tokens+=attempt['output_tokens']
                attempts.append({**{k:attempt[k] for k in ('input_tokens','output_tokens','structured_callback_calls','structured_maximum_tokens')},
                                 'recomputed_input_tokens':len(ids)})
            checks[key]={'cache':call['cache'],'cache_sha256':file_hash(path),'model_and_literal_prompt_verified':True,
                         'strict_parser_passed':True,'attempts':attempts,'post_token_cap':context['post_token_cap_used'],
                         'author_context_key':author,'messages_sha256':digest(messages),'inventory_identity':inv.identity,
                         'fragment_context_sha256':digest([f.payload() for f in fragments])}
        for inv in invs.values():
            key=next(k for k in calls if k.endswith('/'+inv.name));saved=json.loads((source/calls[key]['cache']).read_text())
            allowed_posts={f['post_id'] for f in contexts[key.split('/')[0]]['fragments']}
            for field,value in [('item_ids',[0]*len(inv.items)),('responses',[True]*len(inv.items))]:
                invalid=json.loads(saved['raw']);invalid[field]=value
                try:parse_response(json.dumps(invalid),inv,allowed_posts)
                except ProtocolViolation:
                    negative_controls+=1;negative_records.append({'inventory':inv.name,'invalid_field':field,'rejected':True})
                else:raise ProtocolViolation('Strict parser accepted a negative control')
        if len(checks)!=96 or negative_controls!=6:raise ProtocolViolation('Incomplete exhaustive pilot proof')
        atomic(output/'per_output_checks.json',checks)
        usage=json.loads((study/'usage.json').read_text());atomic(output/'usage_snapshot.json',usage)
        elapsed=sum(v['elapsed_seconds_first_observation'] for v in calls.values())
        if original['actual_token_cost']!={'input':input_tokens,'output':output_tokens}:
            raise ProtocolViolation('Pilot token accounting mismatch')
        proof={'complete':True,'scope':'exhaustive_existing_pilot_certificate_no_scientific_acceptance',
            'previous_veto_preserved':True,'generations_regenerated':0,'authors':32,'outputs_verified':96,
            'preregistered_sample_verified':True,'exact_source_fragments_verified':True,'same_fragments_across_inventories':True,
            'pinned_model':{'repo':model['repo'],'revision':model['revision'],'manifest_sha256':file_hash(ROOT/'data/models/research/qwen3_1_7b/source.json')},
            'verified_pinned_asset_files_sha256':model['files'],'per_output_checks':checks,'author_fragment_checks':author_checks,
            'negative_control_records':negative_records,
            'literal_prompt_document_sha256':file_hash(ROOT/'docs/autonomy/research/PROMPTS.md'),
            'every_output_has_positive_callback_trace':True,'strictly_parsed_outputs':96,'negative_parser_controls_rejected':negative_controls,
            'maximum_actual_input_tokens':max(a['input_tokens'] for c in checks.values() for a in c['attempts']),
            'maximum_actual_output_tokens':max(a['output_tokens'] for c in checks.values() for a in c['attempts']),
            'maximum_post_token_cap':max(c['post_token_cap'] for c in checks.values()),
            'maximum_attempts_per_output':max(len(c['attempts']) for c in checks.values()),
            'minimum_callback_calls_per_output':min(sum(a['structured_callback_calls'] for a in c['attempts']) for c in checks.values()),
            'actual_token_cost':{'input':input_tokens,'output':output_tokens},
            'measured_generation_call_elapsed_seconds':elapsed,'generation_call_timer_source':'calls.json elapsed_seconds_first_observation, monotonic wall time while GPU model loaded',
            'measured_cumulative_P09_gpu_job_hours':usage['phase_spent']['P09']['gpu_hours'],
            'gpu_job_measurement_source':'existing Budget.measured(cuda), monotonic GPU-job allocation hours; includes earlier failed P09 pilot, not isolated to this run',
            'cuda_kernel_busy_time_measured':False,
            'projected_all_1611_authors':original['projected_all_1611_authors'],'projection_is_estimate_not_guaranteed_lower_bound':True,
            'P09_original_caps':next(p['budget'] for p in json.loads(SPEC.read_text())['phases'] if p['id']=='P09'),
            'P09a_generation_gpu_cap':16,'fits_budget_stop_still_in_force':True,
            'target_labels_read':False,'test_authors_used':False,'Q1_comparison_accepted':False,'ROME_implemented':False,
            'psychological_quality_validation_complete':False,'human_validation':False,'real_regressors_trained':0,
            'source_run':str(source),'source_hashes':{str(source/name):file_hash(source/name) for name in ('pilot.json','calls.json','contexts.json','state.json','attempts/questionnaire-resource-pilot-01/analysis.json')},
            'per_output_checks_sha256':file_hash(output/'per_output_checks.json'),'usage_snapshot_sha256':file_hash(output/'usage_snapshot.json'),
            'certificate_source_sha256':file_hash(__file__),'original_verification_sha256':file_hash(stage/'verification.json')}
        atomic(output/'pilot_certificate.json',proof)
    return proof


def verify(output,study):
    proof=json.loads((output/'pilot_certificate.json').read_text())
    if (proof['certificate_source_sha256']!=file_hash(__file__) or not proof['complete'] or proof['outputs_verified']!=96
            or proof['generations_regenerated'] or proof['target_labels_read'] or proof['Q1_comparison_accepted']
            or proof['psychological_quality_validation_complete'] or proof['negative_parser_controls_rejected']!=6):
        raise ProtocolViolation('Incomplete or overclaimed pilot certificate')
    for path,sha in proof['source_hashes'].items():
        if file_hash(path)!=sha:raise ProtocolViolation('Original pilot evidence changed')
    for name,key in [('per_output_checks.json','per_output_checks_sha256'),('usage_snapshot.json','usage_snapshot_sha256')]:
        if file_hash(output/name)!=proof[key]:raise ProtocolViolation('Certificate evidence changed')
    checks=json.loads((output/'per_output_checks.json').read_text())
    if len(checks)!=96 or checks!=proof['per_output_checks'] or len(proof['author_fragment_checks'])!=32:
        raise ProtocolViolation('Missing inline per-output/author checks')
    for c in checks.values():
        if file_hash(Path(proof['source_run'])/c['cache'])!=c['cache_sha256']:
            raise ProtocolViolation('Existing cached generation changed')
        if c['fragment_context_sha256']!=proof['author_fragment_checks'][c['author_context_key']]['fragment_context_sha256']:
            raise ProtocolViolation('Inventory contexts do not match exact common fragments')
    asset_check();return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['certificate','verify'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1')
    a=p.parse_args();v=(certificate if a.action=='certificate' else verify)(a.output.resolve(),a.study.resolve())
    print(json.dumps({k:v[k] for k in ('complete','scope','outputs_verified','generations_regenerated')}))
