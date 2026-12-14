"""Grammar optimization preserves every allowed token on varied complete paths."""
import unittest
from experiments.research.structured import QuestionnaireGrammar
from experiments.research.inference.automaton import IncrementalGrammar

class Tokens:
    eos_token_id=0
    def encode(self,text,add_special_tokens=False):return list(text.encode('ascii'))
    def decode(self,ids,skip_special_tokens=True):return bytes(i for i in ids if i).decode('ascii')

class AutomatonTests(unittest.TestCase):
    def test_exact_allowed_tokens_for_values_nulls_and_support_choices(self):
        for count,lower,upper in [(50,1,5),(60,1,5),(60,-3,3)]:
            for mode in ('all','null','alternating'):
                g=QuestionnaireGrammar(Tokens(),count,lower,upper,[11,223]);fast=IncrementalGrammar(Tokens(),count,lower,upper,[11,223])
                values=[None if mode=='null' or mode=='alternating' and i%2 else lower+(i%(upper-lower+1)) for i in range(count)]
                tokens=list(g.prefix)
                for i,v in enumerate(values):tokens.extend(g.encode(('null' if v is None else str(v))+(',' if i<count-1 else ']')))
                tokens.extend(g.bridge)
                for i,v in enumerate(values):
                    if i:tokens.extend(g.encode(','))
                    tokens.extend(g.encode('[]' if v is None else '['+str((11,223)[i%2])+']'))
                tokens.extend(g.finish)
                for length in range(len(tokens)+1):self.assertEqual(g.allowed(tokens[:length]),fast.allowed(tokens[:length]))
                self.assertEqual(g.allowed(tokens+[0]),fast.allowed(tokens+[0]))
                self.assertEqual(g.allowed(tokens[:5]),fast.allowed(tokens[:5])) # Safe reset on changed/replayed prefix.

if __name__=='__main__':unittest.main()
