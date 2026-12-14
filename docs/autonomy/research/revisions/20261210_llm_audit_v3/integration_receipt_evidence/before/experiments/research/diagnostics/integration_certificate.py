"""Technical integration proof; no scientific phase or budget clearance."""
import argparse
import json
from pathlib import Path
import unittest

from experiments.autonomy.run import atomic
from experiments.research.pipeline import enforce_existing_budget_stop
from experiments.research.protocol import ROOT,Budget,DependencyBlocked,ProtocolViolation,file_hash


PATTERNS=('test_budget_stop.py','test_pipeline.py','test_quality_dependencies.py','test_research_adapters.py')


def bindings():
    paths=[ROOT/'experiments/research'/name for name in ('pipeline.py','auxiliary.py','methods.py')]
    paths += [ROOT/'tests'/name for name in (*PATTERNS,'test_composition.py')]
    paths.append(Path(__file__))
    return {str(p.relative_to(ROOT)):file_hash(p) for p in paths}


def native_stop(study):
    try:enforce_existing_budget_stop(study)
    except DependencyBlocked as error:return str(error)
    raise ProtocolViolation('The existing scientific budget veto was not enforced')


def certificate(output,study):
    output.mkdir(parents=True,exist_ok=True)
    with Budget(study,phase='P00').measured('cpu'):
        suite=unittest.TestSuite()
        for pattern in PATTERNS:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
        with (output/'tests.log').open('w') as stream:
            result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        if not result.wasSuccessful() or result.testsRun!=18:
            raise ProtocolViolation('Integration test coverage incomplete or failed')
        stop=native_stop(study)
    proof={'complete':True,'scope':'technical_integration_only_not_scientific_acceptance',
        'tests_passed':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'tests_log_sha256':file_hash(output/'tests.log'),'source_hashes':bindings(),
        'native_budget_veto':stop,'new_run_cannot_bypass_veto':True,
        'quality_excluded_auxiliary_source_skipped':True,'auxiliary_fit_budget_debited':True,
        'real_research_models_trained':0,'scientific_training_resumed':False,
        'Q1_comparison_accepted':False,'ROME_implemented':False,'budgets_or_evaluation_relaxed':False,
        'human_intervention_required':False}
    atomic(output/'integration.json',proof);return proof


def verify(output,study):
    proof=json.loads((output/'integration.json').read_text())
    if (proof['source_hashes']!=bindings() or proof['tests_log_sha256']!=file_hash(output/'tests.log')
            or proof['tests_passed']!=18 or proof['errors'] or proof['failures'] or not proof['complete']
            or proof['native_budget_veto']!=native_stop(study)
            or proof['scientific_training_resumed'] or proof['Q1_comparison_accepted']
            or proof['ROME_implemented'] or proof['budgets_or_evaluation_relaxed']):
        raise ProtocolViolation('Integration certificate changed or overclaims scientific completion')
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['certificate','verify'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1')
    args=p.parse_args();proof=(certificate if args.action=='certificate' else verify)(args.output.resolve(),args.study.resolve())
    print(json.dumps({key:proof[key] for key in ('complete','scope','tests_passed','scientific_training_resumed')}))
