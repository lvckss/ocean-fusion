"""A fresh numerical run must propagate the existing native budget veto."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.research.pipeline import enforce_existing_budget_stop,run_phase,verify_phase
from experiments.research.protocol import file_hash,DependencyBlocked,ProtocolViolation


class BudgetStopTests(unittest.TestCase):
    def fixture(self,root):
        gate=root/'fit_budget_gate_v3';(gate/'attempts/fit-budget-gate-01').mkdir(parents=True)
        evidence=root/'feasibility/kernel_fit_lower_bound.json';evidence.parent.mkdir()
        report={'families':{'F1':{'mandatory_unique_calibration_fits':42120}},
                'minimum_new_fits_P03_subset':42120,'fits_budget_unchanged':25000,
                'models_trained':0,'real_labels_used':False}
        evidence.write_text(json.dumps(report))
        (gate/'budget_gate.json').write_text(json.dumps({**report,'scope':'technical_budget_infeasibility','complete':True,'budgets_changed':False}))
        (gate/'state.json').write_text(json.dumps({'status':'blocked','job_result':{'returncode':0}}))
        (gate/'attempts/fit-budget-gate-01/analysis.json').write_text('{"decision":"stop"}')
        (gate/'manifest.json').write_text(json.dumps({'protected':{str(evidence.resolve()):file_hash(evidence)}}))
        run=root/'new-run';run.mkdir();(run/'manifest.json').write_text('{"protected":{}}')
        return gate,run,evidence

    def test_existing_native_stop_rejects_a_new_run_before_loading_data(self):
        with tempfile.TemporaryDirectory() as d:
            gate,run,evidence=self.fixture(Path(d))
            with patch('experiments.research.pipeline.remaining',return_value={}),patch('experiments.research.pipeline.Study') as study:
                for phase in ('P00','P01','P09a','P10'):
                    with self.assertRaises(DependencyBlocked):run_phase(run,phase)
                study.assert_not_called()
                self.evidence={'rejected_new_run_phases':['P00','P01','P09a','P10'],
                               'study_constructor_calls':study.call_count,'rejection_before_data_loading':True}

    def test_verifier_cannot_accept_a_new_phase_over_the_budget_stop(self):
        with tempfile.TemporaryDirectory() as d:
            gate,run,evidence=self.fixture(Path(d))
            with patch('experiments.research.pipeline.remaining',return_value={}),patch('experiments.research.pipeline.validate_dataset') as load:
                with self.assertRaises(DependencyBlocked):verify_phase(run,'P00')
                load.assert_not_called()
                self.evidence={'dataset_loader_calls':load.call_count,'rejection_before_data_loading':True}

    def test_missing_modified_or_inconsistent_stop_evidence_fails_closed(self):
        for mutation in ('bound','review','receipt','state'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as d:
                gate,run,evidence=self.fixture(Path(d))
                if mutation=='bound':evidence.write_text('{}')
                elif mutation=='review':(gate/'attempts/fit-budget-gate-01/analysis.json').unlink()
                elif mutation=='receipt':(gate/'budget_gate.json').write_text('{}')
                else:(gate/'state.json').write_text('{"status":"complete"}')
                with self.assertRaises(ProtocolViolation):enforce_existing_budget_stop(Path(d))

    def test_other_studies_are_not_given_a_feasibility_certificate(self):
        with tempfile.TemporaryDirectory() as d:
            # Absence means only that this specific historical veto is absent.
            self.assertIsNone(enforce_existing_budget_stop(Path(d)))


if __name__=='__main__':unittest.main()
