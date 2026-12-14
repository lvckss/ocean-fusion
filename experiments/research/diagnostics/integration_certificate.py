"""Technical integration proof; no scientific phase or budget clearance."""
import argparse
import json
from pathlib import Path
import unittest

from experiments.autonomy.run import atomic
from experiments.research.pipeline import enforce_existing_budget_stop
from experiments.research.protocol import ROOT,Budget,DependencyBlocked,ProtocolViolation,file_hash


PATTERNS=('test_budget_stop.py','test_pipeline.py','test_quality_dependencies.py','test_research_adapters.py')


class EvidenceResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.passed_cases=[];self.details={}
    def addSuccess(self,test):
        super().addSuccess(test);self.passed_cases.append(test.id())
        if hasattr(test,'evidence'):self.details[test.id()]=test.evidence


def veto_files(study):
    gate=study/'fit_budget_gate_v3'
    paths=[study/'feasibility/kernel_fit_lower_bound.json',gate/'manifest.json',gate/'state.json',
           gate/'budget_gate.json',gate/'attempts/fit-budget-gate-01/analysis.json']
    return {str(p.relative_to(study)):file_hash(p) for p in paths}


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
            result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=EvidenceResult).run(suite)
        if not result.wasSuccessful() or result.testsRun!=18:
            raise ProtocolViolation('Integration test coverage incomplete or failed')
        stop=native_stop(study)
    proof={'complete':True,'scope':'technical_integration_only_not_scientific_acceptance',
        'tests_passed':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'passed_test_cases':result.passed_cases,'measured_test_evidence':result.details,
        'tests_log_sha256':file_hash(output/'tests.log'),'source_hashes':bindings(),
        'native_budget_veto':stop,'native_budget_veto_files':veto_files(study),'new_run_cannot_bypass_veto':True,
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
    if proof['native_budget_veto_files']!=veto_files(study) or len(set(proof['passed_test_cases']))!=18:
        raise ProtocolViolation('Missing actual native veto files or named passing cases')
    cases=proof['measured_test_evidence']
    actual=cases['test_research_adapters.AdapterTests.test_auxiliary_full_crossfit_charges_all_nested_fits']
    exhausted=cases['test_research_adapters.AdapterTests.test_auxiliary_charges_only_observed_axes_before_each_fit']
    execute=cases['test_budget_stop.BudgetStopTests.test_existing_native_stop_rejects_a_new_run_before_loading_data']
    verifier=cases['test_budget_stop.BudgetStopTests.test_verifier_cannot_accept_a_new_phase_over_the_budget_stop']
    if (actual!={'observed_axis_fits':160,'expected_axis_fits':160,'all_auxiliary_axis_masks_observed':True}
            or exhausted!={'budget_fit_cap':3,'fits_charged_before_rejection':3,
                            'estimator_constructions_after_budget_exhaustion':0,'fits_charged_after_rejection':3}
            or execute!={'rejected_new_run_phases':['P00','P01','P09a','P10'],
                         'study_constructor_calls':0,'rejection_before_data_loading':True}
            or verifier!={'dataset_loader_calls':0,'rejection_before_data_loading':True}):
        raise ProtocolViolation('Missing measured pre-estimator/pre-data stop or complete-mask auxiliary fit count')
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['certificate','verify'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1')
    args=p.parse_args();proof=(certificate if args.action=='certificate' else verify)(args.output.resolve(),args.study.resolve())
    print(json.dumps({key:proof[key] for key in ('complete','scope','tests_passed','scientific_training_resumed')}))
