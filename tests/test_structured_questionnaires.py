import json,unittest
from experiments.research.structured import QuestionnaireGrammar
from experiments.research.questionnaires import Inventory,parse_response
from experiments.research.protocol import ProtocolViolation

class Characters:
 eos_token_id=1000
 def encode(self,text,add_special_tokens=False):return [ord(c) for c in text]
 def decode(self,ids,skip_special_tokens=True):return ''.join(chr(i) for i in ids if i!=1000)

class StructuredTests(unittest.TestCase):
 def emit(self,grammar):
  tokens=[]
  for _ in range(5000):
   choices=grammar.allowed(tokens)
   if choices==[grammar.eos]:return grammar.tokenizer.decode(tokens)
   tokens.append(min(choices))
  self.fail('Grammar failed to terminate')
 def test_model_choices_preserve_cardinality_and_valid_support(self):
  tokenizer=Characters();grammar=QuestionnaireGrammar(tokenizer,60,1,5,[1,17,3125358])
  inv=Inventory('bfi2-60',tuple('item' for _ in range(60)),1,5,
      domains=tuple(i%5 for i in range(60)),facets=tuple(i%15 for i in range(60)),reverse=(False,)*60)
  raw=self.emit(grammar);values=parse_response(raw,inv,{1,17,3125358})
  self.assertEqual(len(values),60)
  self.assertEqual(set(json.loads(raw)),{'item_ids','responses','support_ids'})
 def test_no_evidence_forces_abstention_without_inventing_support(self):
  grammar=QuestionnaireGrammar(Characters(),50,1,5,[])
  result=json.loads(self.emit(grammar))
  self.assertEqual(result['responses'],[None]*50);self.assertEqual(result['support_ids'],[[] for _ in range(50)])
 def test_invalid_prefix_and_unknown_support_cannot_be_accepted(self):
  grammar=QuestionnaireGrammar(Characters(),60,-3,3,[4])
  with self.assertRaises(ProtocolViolation):grammar.allowed([ord('!')])
  valid=self.emit(grammar).replace('[4]','[9]',1)
  with self.assertRaises(ProtocolViolation):grammar.allowed(Characters().encode(valid))
 def test_response_decisions_include_null_and_all_scale_values(self):
  grammar=QuestionnaireGrammar(Characters(),60,-3,3,[1])
  choices=grammar.allowed(grammar.prefix)
  self.assertIn(ord('n'),choices);self.assertIn(ord('-'),choices)
  self.assertIn(ord('0'),choices);self.assertIn(ord('3'),choices)

if __name__=='__main__':unittest.main()
