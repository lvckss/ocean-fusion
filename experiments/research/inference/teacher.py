"""Frozen, label-free BFI-2 teacher features in resumable SDPA batches.

Cryptographic provenance stays in the cache, not in the model's token budget.
Only post IDs/text are sent to the unchanged questionnaire instruction. This
is an explicitly distinct prompt/backend representation from the old pilot.
No targets, nested predictions, scores, or fitted population parameters are
read. Chunks are execution checkpoints, never study coverage reductions.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from bigfive.mil import BagStore
from experiments.autonomy.run import atomic
from experiments.research.protocol import ROOT,SPEC,Budget,ProtocolViolation,file_hash,digest
from experiments.research.generation import Fragment,questionnaire_messages
from experiments.research.structured import QuestionnaireGrammar
from experiments.research.contexts import pack
from experiments.research.selection import PostSelector,encode_items
from experiments.research.questionnaires import parse_response
from experiments.research.diagnostics.questionnaire_pilot import authors,inventory,asset_check


class PromptFragment(Fragment):
    def payload(self):return {'post_id':self.post_id,'fragment_text':self.text}


class TextOnlySelector(PostSelector):
    def fragments(self,*args,**kwargs):
        return [PromptFragment(f.author_id,f.post_id,f.body_sha256,f.start,f.text)
                for f in super().fragments(*args,**kwargs)]


def signature(source,inv,fragments,members,contexts,dtype):
    messages=questionnaire_messages(inv,fragments)
    return {'version':'teacher-sdpa-b4-ids-text-v1','model':source,'inventory':inv.identity,
        'messages':messages,'provenance':[Fragment.payload(f) for f in fragments],
        'batch_members':members,'batch_context_hashes':[digest(contexts[str(a)]) for a in members],
        'attention_backend':'sdpa','padding':'left','dtype':str(dtype),'greedy':True,'thinking':False,
        'output_cap':1024,'decoder_source_sha256':file_hash(ROOT/'experiments/research/structured.py')}


def response_path(cache, sig, author):
    # Nonempty legacy provenance already includes this author's opaque ID.
    # Empty prompts need an explicit author-bound storage key: two empty
    # authors in the same fixed batch otherwise have identical signatures.
    key = digest(sig) if sig['provenance'] else digest({'author_index':int(author),'signature':sig})
    return cache/'responses'/(key+'.json')


def compatible_response_path(cache, sig, author, contexts):
    path=response_path(cache,sig,author)
    if path.exists() or sig['provenance']:return path
    legacy=cache/'responses'/(digest(sig)+'.json')
    empty=[a for a in sig['batch_members'] if not contexts[str(a)]['fragments']]
    if legacy.exists() and empty==[author]:
        saved=json.loads(legacy.read_text())
        if saved['author_index']==author and saved['signature']==sig:return legacy
    return path


def effective_records(cache):
    """Keep old files auditable; never count ambiguous empty legacy entries."""
    records={};ignored=[]
    for path in (cache/'responses').glob('*.json'):
        saved=json.loads(path.read_text());a=saved['author_index'];sig=saved['signature']
        contexts={str(i):json.loads((cache/'contexts'/f'{i}.json').read_text()) for i in sig['batch_members']}
        expected=compatible_response_path(cache,sig,a,contexts)
        if path!=expected:
            if not sig['provenance'] and path.stem==digest(sig):
                ignored.append({'file':str(path),'sha256':file_hash(path),'author':a,
                                'reason':'legacy empty key is ambiguous or superseded'});continue
            raise ProtocolViolation('Unknown teacher response storage identity')
        if a in records:raise ProtocolViolation('Multiple effective teacher responses for one author')
        records[a]=path
    return records,ignored


def run(output,study,max_new_batches):
    import torch
    import inspect
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    if max_new_batches<1:raise ProtocolViolation('A generation chunk must contain positive work')
    output.mkdir(parents=True,exist_ok=True);cache=study/'teacher_bfi2_v5';cache.mkdir(exist_ok=True)
    (cache/'contexts').mkdir(exist_ok=True);(cache/'responses').mkdir(exist_ok=True)
    source=asset_check();roster,pilot_order=authors();order=pilot_order+[a for a in range(len(roster)) if a not in pilot_order]
    invs=inventory(study);inv=next(i for i in invs if i.name=='bfi2-60');budget=Budget(study,phase='P09')
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/research/qwen3_1_7b',local_files_only=True,padding_side='left')
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    context_binding={'prompt_variant':'post_ids_and_text_only_full_provenance_outside_model','model_manifest_sha256':file_hash(ROOT/'data/models/research/qwen3_1_7b/source.json'),
        'inventories':[i.identity for i in invs],'input_manifest_sha256':file_hash(ROOT/'data/features_v3/post_embeddings/inputs/manifest.json'),
        'selector':'R3-k32-IPIP50','selector_source_sha256':file_hash(ROOT/'experiments/research/selection.py'),
        'packing_source_sha256':file_hash(ROOT/'experiments/research/contexts.py'),
        'prompt_payload_source_sha256':hashlib.sha256(inspect.getsource(PromptFragment).encode()).hexdigest(),
        'transformers_version':transformers.__version__,'torch_version':torch.__version__,
        'dtype':str(dtype),'attention_backend':'sdpa','batch_size':4,'author_order_sha256':digest(order)}
    if (cache/'binding.json').exists() and json.loads((cache/'binding.json').read_text())!=context_binding:
        raise ProtocolViolation('Teacher cache has a different context definition')
    atomic(cache/'binding.json',context_binding)
    pending=[];contexts={};fragments_by_author={}
    with budget.measured('cpu'):
        bag=BagStore(ROOT/'data/features_v3/post_embeddings','mpnet',ROOT/'experiments/results/semantic_mil_v1/author_moments/mpnet')
        if [a['username'] for a in bag.authors]!=[a['username'] for a in roster]:raise ProtocolViolation('Teacher roster differs from original rows')
        # Original signed author moments exist; select() uses no target values.
        selector=TextOnlySelector(bag);queries,_=encode_items([next(i for i in invs if i.name=='ipip50')],study/'items50')
        domains=np.asarray(next(i for i in invs if i.name=='ipip50').domains)
        for offset in range(0,len(order),4):
            members=order[offset:offset+4]
            for a in members:
                path=cache/'contexts'/f'{a}.json'
                if path.exists():context=json.loads(path.read_text())
                else:
                    rows=selector.select(a,'R3',32,queries,domains)
                    fragments,cap,length=pack(selector,a,rows,tokenizer,inventories=invs)
                    context={'author_index':a,'author_id':fragments[0].author_id if fragments else 'empty-author-'+str(a),
                        'rows':rows.tolist(),'post_token_cap':cap,'maximum_prompt_tokens':length,
                        'fragments':[Fragment.payload(f) for f in fragments]}
                    atomic(path,context)
                rows=np.asarray(context['rows'],dtype=int)
                if np.any(bag.index['author_index'][rows]!=a):raise ProtocolViolation('Cross-author cached context')
                bodies={int(bag.index[row]['source_post_id']):body for row,body in zip(rows,selector.corpus.texts(rows))}
                expected_author='author-'+hashlib.sha256(roster[a]['username'].encode()).hexdigest()[:16] if context['fragments'] else 'empty-author-'+str(a)
                if context['author_id']!=expected_author:raise ProtocolViolation('Cached context identity mismatch')
                for f in context['fragments']:
                    body=bodies[f['post_id']];start=f['fragment_start'];text=f['fragment_text']
                    if hashlib.sha256(body.encode()).hexdigest()!=f['body_sha256'] or body[start:start+len(text)]!=text:
                        raise ProtocolViolation('Cached fragment differs from actual source body/offset')
                contexts[str(a)]=context
                fragments_by_author[a]=[PromptFragment(context['author_id'],f['post_id'],f['body_sha256'],f['fragment_start'],f['fragment_text']) for f in context['fragments']]
            group=[]
            for a in members:
                sig=signature(source,inv,fragments_by_author[a],members,contexts,dtype);path=compatible_response_path(cache,sig,a,contexts)
                if path.exists():
                    saved=json.loads(path.read_text())
                    if saved['author_index']!=a:raise ProtocolViolation('Cached response belongs to another author')
                    if saved['signature']!=sig:raise ProtocolViolation('Teacher signature mismatch')
                    parse_response(saved['raw'],inv,{f.post_id for f in fragments_by_author[a]})
                else:group.append(a)
            if group:
                pending.append(members)
                if len(pending)>=max_new_batches:break
        selector.close();bag.X._mmap.close();bag.index._mmap.close();del selector,bag
    calls=[];started=time.monotonic();batch_timings=[]
    gpu_total=torch.cuda.get_device_properties(0).total_memory;gpu_cap=min(10*1024**3,int(.85*gpu_total))
    if pending:
        torch.set_num_threads(4)
        with budget.measured('cuda'):
            model=AutoModelForCausalLM.from_pretrained(ROOT/'data/models/research/qwen3_1_7b',local_files_only=True,dtype=dtype,attn_implementation='sdpa').to('cuda').eval()
            cap=min(10*1024**3,int(.85*torch.cuda.get_device_properties(0).total_memory))
            for members in pending:
                payloads=[questionnaire_messages(inv,fragments_by_author[a]) for a in members]
                encoded=tokenizer.apply_chat_template(payloads,tokenize=True,add_generation_prompt=True,enable_thinking=False,
                                                     return_dict=True,return_tensors='pt',padding=True)
                length=encoded['input_ids'].shape[1]
                if length>4096:raise ProtocolViolation('Teacher input exceeds context limit')
                grammars=[]
                for a in members:
                    g=QuestionnaireGrammar(tokenizer,60,1,5,[f.post_id for f in fragments_by_author[a]])
                    if g.maximum_tokens>1024:raise ProtocolViolation('Questionnaire cannot fit output cap')
                    g.encode=lru_cache(maxsize=None)(g.encode);grammars.append(g)
                def allowed(batch_id,input_ids):
                    tokens=input_ids[length:].tolist();g=grammars[batch_id]
                    if tokenizer.eos_token_id in tokens:return [tokenizer.eos_token_id]
                    g.callback_invocations+=1;return g.allowed(tokens)
                inputs={k:v.to('cuda') for k,v in encoded.items()};budget.charge(input_tokens=int(encoded['attention_mask'].sum()))
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.monotonic()
                with torch.inference_mode():generated=model.generate(**inputs,do_sample=False,max_new_tokens=1024,pad_token_id=tokenizer.pad_token_id,prefix_allowed_tokens_fn=allowed)
                torch.cuda.synchronize();elapsed=time.monotonic()-tick;peak=torch.cuda.max_memory_reserved()
                if peak>cap:raise ProtocolViolation('Teacher GPU memory cap exceeded')
                batch_timings.append({'members':members,'seconds':elapsed,'peak_vram_bytes':peak})
                for i,a in enumerate(members):
                    tokens=generated[i,length:].tolist()
                    if tokenizer.eos_token_id in tokens:tokens=tokens[:tokens.index(tokenizer.eos_token_id)+1]
                    raw=tokenizer.decode(tokens,skip_special_tokens=True);values=parse_response(raw,inv,{f.post_id for f in fragments_by_author[a]})
                    sig=signature(source,inv,fragments_by_author[a],members,contexts,dtype);path=compatible_response_path(cache,sig,a,contexts)
                    saved={'signature':sig,'raw':raw,'input_tokens':int(encoded['attention_mask'][i].sum()),'output_tokens':len(tokens),
                        'grammar_callbacks':grammars[i].callback_invocations,'finite_items':int(np.isfinite(values).sum()),
                        'generation_batch_seconds':elapsed,'peak_vram_bytes':peak,'author_index':a,'target_labels_used':False}
                    if not path.exists():atomic(path,saved)
                    else:saved=json.loads(path.read_text())
                    budget.charge(output_tokens=len(tokens));calls.append({'author':a,'cache':str(path),'sha256':file_hash(path),
                        'input_tokens':saved['input_tokens'],'output_tokens':saved['output_tokens'],'callbacks':saved['grammar_callbacks'],'finite_items':saved['finite_items'],
                        'strict_parser_passed':True,'post_provenance_verified':True,'context_sha256':digest(contexts[str(a)]),
                        'message_sha256':digest(sig['messages'])})
                atomic(output/'progress.json',{'new_calls':len(calls),'planned_batches':len(pending),'calls':calls})
                del generated,inputs,encoded;torch.cuda.empty_cache()
            del model;torch.cuda.empty_cache()
    records,ignored=effective_records(cache);cached_authors=set(records)
    proof={'complete':True,'scope':'teacher_input_chunk_only_not_Q1_or_psychological_validation','planned_new_batches':len(pending),
        'new_calls':len(calls),'total_cached_authors':len(cached_authors),'total_required_authors':1611,'dataset_complete':cached_authors==set(range(1611)),
        'calls':calls,'target_labels_read':False,'test_target_labels_available':False,'observed_label_files_read':[],
        'real_regressors_trained':0,'author_order_label_free':True,'prompt_variant':'ids_text_only_with_full_hashed_provenance_in_cache',
        'model_revision':source['revision'],'attention_backend':'sdpa','batch_size':4,'greedy':True,
        'model_repo':source['repo'],'pinned_asset_hashes':source['files'],'literal_template_sha256':file_hash(ROOT/'docs/autonomy/research/PROMPTS.md'),
        'batch_timings_synchronized':batch_timings,'gpu_total_bytes':gpu_total,'gpu_capacity_fraction':.85,
        'gpu_absolute_cap_bytes':10*1024**3,'gpu_reserved_cap_bytes':gpu_cap,
        'contexts_verified':{str(c['author']):{'context_sha256':digest(contexts[str(c['author'])]),
            'post_token_cap':contexts[str(c['author'])]['post_token_cap'],'maximum_total_prompt_tokens':contexts[str(c['author'])]['maximum_prompt_tokens'],
            'source_body_offsets_and_author_verified':True,
            'fragment_records':[[f['post_id'],f['body_sha256'],f['fragment_start'],f['fragment_start']+len(f['fragment_text']),
                                hashlib.sha256(f['fragment_text'].encode()).hexdigest()] for f in contexts[str(c['author'])]['fragments']]}
            for c in calls},
        'cache_binding_sha256':file_hash(cache/'binding.json'),'source_sha256':file_hash(__file__),
        'cache_identity':'author_bound_empty_v2; nonempty_and_unambiguous_legacy_v1_readonly',
        'ignored_ambiguous_or_superseded_legacy_entries':ignored,
        'questionnaire_schema':{'entries':60,'finite_item_range_inclusive':[0,60],
            'null_is_valid_abstention':True,'all_null_with_empty_support_is_valid':True},
        'elapsed_seconds':time.monotonic()-started,'no_cross_backend_legacy_response_aliasing':True}
    atomic(output/'teacher_chunk.json',proof);return proof


def verify(output):
    proof=json.loads((output/'teacher_chunk.json').read_text());inv=next(i for i in inventory(output.parent) if i.name=='bfi2-60')
    if not proof['complete'] or proof['target_labels_read'] or proof['real_regressors_trained']:raise ProtocolViolation('Teacher chunk overclaims scientific acceptance')
    for call in proof['calls']:
        path=Path(call['cache'])
        if file_hash(path)!=call['sha256']:raise ProtocolViolation('Cached teacher output changed')
        saved=json.loads(path.read_text());frags=saved['signature']['provenance']
        if saved['author_index']!=call['author']:raise ProtocolViolation('Response author identity differs')
        cache=output.parent/'teacher_bfi2_v5';sig=saved['signature']
        contexts={str(a):json.loads((cache/'contexts'/f'{a}.json').read_text()) for a in sig['batch_members']}
        if path!=compatible_response_path(cache,sig,call['author'],contexts):raise ProtocolViolation('Ambiguous response key')
        parse_response(saved['raw'],inv,{f['post_id'] for f in frags})
        if call['callbacks']<=0 or call['input_tokens']>4096 or call['output_tokens']>1024:raise ProtocolViolation('Teacher token/grammar limit violated')
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','verify']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1');p.add_argument('--batches',type=int,default=8)
    a=p.parse_args();v=run(a.output.resolve(),a.study.resolve(),a.batches) if a.action=='run' else verify(a.output.resolve())
    print(json.dumps({k:v[k] for k in ('complete','scope','new_calls','total_cached_authors','dataset_complete')}))
