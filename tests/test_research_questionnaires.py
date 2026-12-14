"""Synthetic scoring and generation-payload guards; no generator/model calls."""
import json
import unittest
import numpy as np
from experiments.research.questionnaires import Inventory,answer_features,parse_response,response_candidates
from experiments.research.generation import Fragment,questionnaire_messages,validate_evidence,FrozenGenerator
from experiments.research.protocol import ProtocolViolation


class QuestionnaireTests(unittest.TestCase):
    def setUp(self):
        self.inv=Inventory('bfi2-60',tuple('item '+str(i) for i in range(60)),1,5,
                           domains=tuple(i%5 for i in range(60)),facets=tuple(i%15 for i in range(60)),
                           reverse=tuple(i%2==0 for i in range(60)))

    def test_reverse_scoring_and_abstention_masks(self):
        a=np.full((2,60),5.);a[1,:]=np.nan
        values=answer_features(a,self.inv,aggregate=True)
        self.assertEqual(values.shape,(2,161))
        self.assertEqual(values[0,121],3.)
        self.assertTrue(np.isnan(values[1,121]));self.assertEqual(values[1,120],0)
        self.assertTrue((values[1,60:120]==0).all())

    def test_question_generation_has_no_target_input_or_type_hint(self):
        f=Fragment.from_body('opaque-1',4,'I enjoy making art.')
        messages=questionnaire_messages(self.inv,[f])
        payload=messages[-1]['content']
        self.assertNotIn('true_type',payload);self.assertNotIn('authorized_training_traits',payload)
        self.assertIn('I enjoy making art.',payload)
        with self.assertRaises(TypeError):FrozenGenerator.answer(None,self.inv,[f],labels=[1]*5)
        with self.assertRaises(ProtocolViolation):questionnaire_messages(self.inv,[f,Fragment.from_body('different',5,'Other')])

    def test_response_requires_all_ids_valid_scale_and_support(self):
        value={'item_ids':list(range(1,61)),'responses':[3]*60,'support_ids':[[4]]*60}
        self.assertTrue(np.isfinite(parse_response(json.dumps(value),self.inv,{4})).all())
        value['responses'][0]=True
        with self.assertRaises(ProtocolViolation):parse_response(json.dumps(value),self.inv,{4})
        value['responses'][0]=None;value['support_ids'][0]=[]
        self.assertTrue(np.isnan(parse_response(json.dumps(value),self.inv,{4})[0]))
        value['support_ids'][1]=[99]
        with self.assertRaises(ProtocolViolation):parse_response(json.dumps(value),self.inv,{4})

    def test_boolean_item_and_support_ids_are_not_integer_ids(self):
        value={'item_ids':list(range(1,61)),'responses':[None]*60,'support_ids':[[] for _ in range(60)]}
        value['item_ids'][0]=True
        with self.assertRaises(ProtocolViolation):parse_response(json.dumps(value),self.inv,{1})
        value['item_ids'][0]=1;value['responses'][0]=3;value['support_ids'][0]=[True]
        with self.assertRaises(ProtocolViolation):parse_response(json.dumps(value),self.inv,{1})

    def test_evidence_rejects_fabricated_offsets_and_wrong_facets(self):
        f=Fragment.from_body('opaque',3,'I love art.')
        observation={'post_id':3,'body_sha256':f.body_sha256,'start':0,'end':11,'quote':'I love art.',
          'construct':'openness','facet':'aesthetic_sensitivity','polarity':'positive','subject':'self',
          'negated':False,'time_scope':'uncertain','context':'preferences','confidence':'medium'}
        value={'author_id':'opaque','observations':[observation],'abstain_reason':None}
        self.assertEqual(len(validate_evidence(json.dumps(value),'opaque',[f])['observations']),1)
        observation['start']=1
        with self.assertRaises(ProtocolViolation):validate_evidence(json.dumps(value),'opaque',[f])
        observation['start']=0;observation['facet']='trust'
        with self.assertRaises(ProtocolViolation):validate_evidence(json.dumps(value),'opaque',[f])

    def test_all_77_candidates_include_semantic_control(self):
        from pathlib import Path
        spec=json.loads(Path('docs/autonomy/research/PHASES.json').read_text())['grids']
        blocks={'luar_mean':np.zeros((2,512))}
        for name in ('rome-mbti60','ipip50','bfi2-60'):
            for form in ('raw','aggregate'):blocks[name+'__'+form]=np.zeros((2,3))
        candidates=response_candidates(blocks,spec)
        self.assertEqual(len(candidates),77)
        self.assertEqual(sum('luar_mean' in c.blocks for c in candidates),22)

if __name__=='__main__':unittest.main()
