"""Executable checks of the cached crossfit verifier, without real-data fits."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import joblib
import numpy as np

from experiments.research.jobs.fixed_fusion import FixedFusion
from experiments.research.jobs.verify_fusion import verify_fixed_fusions
from experiments.research.protocol import ProtocolViolation
from experiments.research.tabular import nested_outer


class Mean:
    def __init__(self, shift):
        self.shift = shift; self.identity = 'synthetic-mean-' + str(shift)

    def predict(self, scope, rows, seed):
        scope.assert_predict(rows)
        return {'predictions': np.broadcast_to(np.nanmean(scope.values, axis=0) + self.shift,
            (len(rows), 5)).copy(), 'fit_audit': scope.audit()}


class FusionProofTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name); self.private = root / 'private'; self.output = root / 'out'
        rng = np.random.default_rng(42); y = rng.uniform(10, 90, (25, 5)); y[0, 0] = 0; y[1, 2] = np.nan
        self.study = SimpleNamespace(data={'y': y, 'folds': np.arange(25) % 5})
        self.base = Mean(0); self.components = {'extra': Mean(5)}; self.experiments = {}
        for mode in ('global', 'trait'):
            key = 'base+extra-' + mode
            procedure = FixedFusion(self.base, self.components['extra'], self.private / 'fusions/extra', mode)
            directory = self.output / 'experiments' / key
            nested_outer(procedure, y, self.study.data['folds'], directory)
            self.experiments[key] = {'directory': str(directory.relative_to(self.output))}

    def verify(self):
        return verify_fixed_fusions(self.study, self.base, self.components,
            self.private, self.output, self.experiments)

    def test_exact_complete_branch_calibration_and_outer_predictions(self):
        proof = self.verify()
        self.assertEqual(proof['actual_outer_fusions_verified'], 10)
        self.assertEqual(proof['actual_complete_branch_crossfits_verified'], 60)
        self.assertEqual(proof['new_regressor_fits_for_verifier'], 0)

    def test_changed_external_prediction_is_rejected(self):
        path = self.output / self.experiments['base+extra-global']['directory'] / 'sealed_predictions.npy'
        values = np.load(path); values[0, 0] += 1; np.save(path, values)
        with self.assertRaisesRegex(ProtocolViolation, 'saved outer predictions'):
            self.verify()

    def test_changed_calibration_ancestry_is_rejected(self):
        path = next((self.private / 'fusions/extra').glob('*.joblib'))
        record = joblib.load(path); record['result']['calibration'][0, 0, 0] += 1
        joblib.dump(record, path)
        with self.assertRaisesRegex(ProtocolViolation, 'complete tuned-branch crossfit'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
