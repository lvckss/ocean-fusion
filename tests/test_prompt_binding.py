"""Bind runtime prompts literally to the frozen Markdown, not an informal rewrite."""
import unittest
from experiments.research.generation import _prompt_block,questionnaire_messages,evidence_messages,Fragment
from experiments.research.questionnaires import Inventory

class PromptBindingTests(unittest.TestCase):
 def test_questionnaire_preserves_exact_system_and_required_json_example(self):
  inv=Inventory('rome-mbti60',tuple('question' for _ in range(60)),-3,3)
  fragment=Fragment.from_body('opaque',3,'synthetic unique text')
  result=questionnaire_messages(inv,[fragment])
  self.assertEqual(result[0]['content'],_prompt_block('## Q1: respuestas desde publicaciones, sin ninguna etiqueta',0))
  self.assertIn('{"item_ids":[],"responses":[],"support_ids":[]}',result[1]['content'])
  self.assertEqual(result[1]['content'].count('synthetic unique text'),1)
  self.assertIn('ITEMS_JSON',_prompt_block('## Q1: respuestas desde publicaciones, sin ninguna etiqueta',1))
 def test_evidence_keeps_frozen_system_and_explicit_schema(self):
  fragment=Fragment.from_body('opaque',3,'synthetic unique text')
  for kind in ('E1','E2'):
   result=evidence_messages('opaque',[fragment],kind)
   self.assertEqual(result[0]['content'],_prompt_block('## E1: evidencia conductual',0))
   self.assertIn('"body_sha256"',result[1]['content'])
   self.assertEqual(result[1]['content'].count('synthetic unique text'),1)

if __name__=='__main__':unittest.main()
