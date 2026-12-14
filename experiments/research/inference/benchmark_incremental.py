"""Same paired cost benchmark with an equivalent incremental grammar executor."""
import argparse
import json
from pathlib import Path
import unittest
from experiments.autonomy.run import atomic
from experiments.research.protocol import ROOT,file_hash,ProtocolViolation
from experiments.research.inference import benchmark as original
from experiments.research.inference.automaton import IncrementalGrammar

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1');a=p.parse_args()
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName('experiments.research.inference.test_automaton'))
    if not result.wasSuccessful():raise ProtocolViolation('Incremental grammar differs from original token language')
    original.QuestionnaireGrammar=IncrementalGrammar
    proof=original.benchmark(a.output.resolve(),a.study.resolve())
    proof.update(decoder_executor='incremental_same_literal_token_grammar',grammar_equivalence_tests_passed=result.testsRun,
                 incremental_source_sha256=file_hash(Path(__file__).with_name('automaton.py')))
    atomic(a.output/'benchmark.json',proof);print(json.dumps(proof))
