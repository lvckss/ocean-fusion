"""Full prompt caps must count actual tokens, including retry and JSON metadata."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from experiments.research.contexts import pack
from experiments.research.generation import Fragment,questionnaire_messages,_prompt_block
from experiments.research.questionnaires import Inventory
from experiments.research.selection import PostSelector
from experiments.research.protocol import ROOT,ProtocolViolation


class MappingDefaultTokenizer:
    def apply_chat_template(self,messages,*,return_dict=True,**kwargs):
        n=sum(len(m['content'])+8 for m in messages)
        return {'input_ids':list(range(n)),'attention_mask':[1]*n} if return_dict else list(range(n))


class FixedFragments:
    def fragments(self,author,rows,tokenizer,*,post_token_cap):
        return [] if not post_token_cap else [Fragment.from_body('opaque',1,'x'*4000,end=post_token_cap)]


class ContextBudgetTests(unittest.TestCase):
    def test_mapping_default_cannot_bypass_full_prompt_and_retry_token_cap(self):
        tokenizer=MappingDefaultTokenizer();inv=Inventory('rome-mbti60',tuple('q' for _ in range(60)),-3,3)
        fragments,cap,reported=pack(FixedFragments(),0,[0],tokenizer,inventories=[inv])
        messages=questionnaire_messages(inv,fragments)
        retry=messages+[{'role':'user','content':_prompt_block('## Reintentos y controles',0)}]
        sizes=[len(tokenizer.apply_chat_template(m,return_dict=False)) for m in (messages,retry)]
        self.assertGreater(reported,2);self.assertEqual(reported,max(sizes))
        self.assertLessEqual(max(sizes),4096);self.assertLess(cap,2048)

    @unittest.skipUnless((ROOT/'data/models/research/qwen3_1_7b/tokenizer_config.json').exists(),'local pinned tokenizer not present')
    def test_real_tokenizer_matches_generator_tensor_length_for_all_inventories(self):
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/research/qwen3_1_7b',local_files_only=True)
        index=np.zeros(32,dtype=[('author_index','i8'),('source_post_id','i8')]);index['source_post_id']=np.arange(1000001,1000033)
        selector=PostSelector.__new__(PostSelector)
        selector.bags=SimpleNamespace(index=index,authors=[{'username':'synthetic-context-test'}])
        selector.corpus=SimpleNamespace(texts=lambda rows:['I enjoy drawing, and I spend quiet evenings reading books. '+str(i) for i in rows])
        inputs=ROOT/'experiments/results/research_bigfive_v1/inputs'
        inventories=[Inventory(**json.loads((inputs/(name+'.json')).read_text())) for name in ('rome-mbti60','ipip50','bfi2-60')]
        fragments,cap,reported=pack(selector,0,np.arange(32),tokenizer,inventories=inventories)
        sizes=[]
        for inv in inventories:
            messages=questionnaire_messages(inv,fragments)
            for attempt in (messages,messages+[{'role':'user','content':_prompt_block('## Reintentos y controles',0)}]):
                tensor=tokenizer.apply_chat_template(attempt,tokenize=True,add_generation_prompt=True,
                        enable_thinking=False,return_dict=True,return_tensors='pt')
                sizes.append(int(tensor['input_ids'].shape[1]))
        self.assertEqual(max(sizes),reported);self.assertLessEqual(reported,4096);self.assertLessEqual(cap,2048)
        self.assertTrue(fragments)

if __name__=='__main__':unittest.main()
