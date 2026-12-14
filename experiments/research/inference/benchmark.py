"""Bounded real batching benchmark on four unchanged train-only pilot prompts.

No target labels, model selection scores, post embeddings or new supervisor.
Teacher outputs are compared with the archived pilot; no equivalence beyond
these actual observations is claimed. Hardware choices depend only on cost.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

from experiments.autonomy.run import atomic
from experiments.research.protocol import ROOT,Budget,ProtocolViolation,file_hash
from experiments.research.generation import Fragment,questionnaire_messages
from experiments.research.structured import QuestionnaireGrammar
from experiments.research.questionnaires import parse_response
from experiments.research.diagnostics.questionnaire_pilot import inventory,asset_check


def benchmark(output,study):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);source=asset_check()
    prior=study/'questionnaire_resource_pilot_v3_corrected'
    pilot=json.loads((prior/'pilot.json').read_text());contexts=json.loads((prior/'contexts.json').read_text());calls=json.loads((prior/'calls.json').read_text())
    inv=next(i for i in inventory(study) if i.name=='bfi2-60');authors=pilot['sampled_author_indices'][:4]
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/research/qwen3_1_7b',local_files_only=True,padding_side='left')
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    payloads=[]
    for author in authors:
        c=contexts[str(author)];fragments=[Fragment(c['author_id'],f['post_id'],f['body_sha256'],f['fragment_start'],f['fragment_text']) for f in c['fragments']]
        saved=json.loads((prior/calls[str(author)+'/'+inv.name]['cache']).read_text())
        messages=questionnaire_messages(inv,fragments)
        if messages!=saved['signature']['messages']:raise ProtocolViolation('Benchmark prompt differs from original pilot')
        payloads.append((author,fragments,messages,saved))
    budget=Budget(study,phase='P09');trials=[]
    with budget.measured('cuda'):
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model=AutoModelForCausalLM.from_pretrained(ROOT/'data/models/research/qwen3_1_7b',local_files_only=True,
                 dtype=dtype,attn_implementation='sdpa').to('cuda').eval()
        cap=min(10*1024**3,int(.85*torch.cuda.get_device_properties(0).total_memory))
        for batch_size in (1,2,4):
            elapsed=0.;peak=0;rows=[]
            # Conservative KV + work-buffer estimate before attempting the batch.
            cfg=model.config;head=getattr(cfg,'head_dim',cfg.hidden_size//cfg.num_attention_heads)
            kv=2*cfg.num_hidden_layers*cfg.num_key_value_heads*head*(4096+1024)*2*batch_size
            if torch.cuda.memory_allocated()+kv+2*1024**3>cap:
                trials.append({'batch_size':batch_size,'skipped':'conservative_memory_estimate','estimated_bytes':torch.cuda.memory_allocated()+kv+2*1024**3});continue
            for start in range(0,len(payloads),batch_size):
                subset=payloads[start:start+batch_size]
                encoded=tokenizer.apply_chat_template([p[2] for p in subset],tokenize=True,add_generation_prompt=True,
                         enable_thinking=False,return_dict=True,return_tensors='pt',padding=True)
                if encoded['input_ids'].shape[1]>4096:raise ProtocolViolation('Batch prompt exceeds frozen limit')
                grammars=[]
                for _,fragments,_,_ in subset:
                    g=QuestionnaireGrammar(tokenizer,len(inv.items),inv.lower,inv.upper,[f.post_id for f in fragments])
                    g.encode=lru_cache(maxsize=None)(g.encode);grammars.append(g)
                length=encoded['input_ids'].shape[1]
                def allowed(batch_id,input_ids):
                    tokens=input_ids[length:].tolist();g=grammars[batch_id]
                    if tokenizer.eos_token_id in tokens:return [tokenizer.eos_token_id]
                    g.callback_invocations+=1;return g.allowed(tokens)
                inputs={k:v.to('cuda') for k,v in encoded.items()};budget.charge(input_tokens=int(encoded['attention_mask'].sum()))
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.monotonic()
                with torch.inference_mode():
                    generated=model.generate(**inputs,do_sample=False,max_new_tokens=1024,pad_token_id=tokenizer.pad_token_id,
                                              prefix_allowed_tokens_fn=allowed)
                torch.cuda.synchronize();seconds=time.monotonic()-tick;elapsed+=seconds
                peak=max(peak,torch.cuda.max_memory_reserved())
                if peak>cap:raise ProtocolViolation('Actual benchmark memory reservation exceeded frozen cap')
                for i,(author,fragments,messages,saved) in enumerate(subset):
                    tokens=generated[i,length:].tolist()
                    if tokenizer.eos_token_id in tokens:tokens=tokens[:tokens.index(tokenizer.eos_token_id)+1]
                    raw=tokenizer.decode(tokens,skip_special_tokens=True);parse_response(raw,inv,{f.post_id for f in fragments})
                    budget.charge(output_tokens=len(tokens))
                    current=json.loads(raw);old=json.loads(saved['raw'])
                    rows.append({'author':author,'strict_parser_passed':True,'output_tokens':len(tokens),
                                 'input_tokens':int(encoded['attention_mask'][i].sum()),
                                 'grammar_callbacks':grammars[i].callback_invocations,'same_answers_as_legacy':current['responses']==old['responses'],
                                 'same_support_as_legacy':current['support_ids']==old['support_ids']})
                    atomic(output/f'b{batch_size}-a{author}.json',{'raw':raw,'messages_sha256':__import__('hashlib').sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest()})
                del generated,inputs,encoded;torch.cuda.empty_cache()
            legacy=sum(calls[str(a)+'/'+inv.name]['elapsed_seconds_first_observation'] for a in authors)
            trial={'batch_size':batch_size,'authors':len(rows),'generation_seconds':elapsed,'legacy_same_prompts_seconds':legacy,
                   'observed_speedup':legacy/elapsed,'peak_vram_bytes':peak,'vram_cap_bytes':cap,'per_output':rows,
                   'cuda_synchronize_before_and_after':True,'literal_tokenization_memoized':True,
                   'maximum_input_tokens':max(r['input_tokens'] for r in rows)}
            trials.append(trial);atomic(output/'progress.json',{'trials':trials})
        del model;torch.cuda.empty_cache()
    result={'complete':True,'scope':'four_train_author_paired_inference_cost_benchmark_not_Q1_or_psychological_validation',
        'target_labels_read':False,'test_authors_used':False,'trials':trials,'model_revision':source['revision'],
        'attention_backend':'sdpa','padding':'left','greedy':True,'checkpoint_and_prompts_unchanged':True,
        'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,
        'gpu_capacity_fraction':.85,'gpu_absolute_cap_bytes':10*1024**3,
        'legacy_compatibility_scope':'Only actual paired outputs; do not infer universal bitwise equivalence',
        'source_sha256':file_hash(__file__),'original_pilot_sha256':file_hash(prior/'pilot.json')}
    atomic(output/'benchmark.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1');a=p.parse_args()
    print(json.dumps(benchmark(a.output.resolve(),a.study.resolve())))
