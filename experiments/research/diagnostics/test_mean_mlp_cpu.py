import json
import copy
import os
from contextlib import nullcontext
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from experiments.research.jobs.mean_mlp_cpu import MeanMLPCPU
from experiments.research.jobs.verify_mean_mlp import audit_cpu_components
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.native import FeatureBags
from experiments.research.protocol import Targets, ProtocolViolation


class Counter:
    def __init__(self):
        self.fits = 0

    def charge(self, **increments):
        self.fits += increments.get('fits', 0)

    def measured(self, device):
        if device != 'cpu':
            raise AssertionError('Unexpected CUDA request')
        return nullcontext()


def examples():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(18, 4))
    empty = np.zeros(18, dtype=bool); empty[0] = True
    y = rng.uniform(0, 100, size=(18, 5)); y[0, 0] = 0.; y[2, 3] = np.nan
    return values, empty, y


class MeanMLPCPUTests(unittest.TestCase):
    def test_real_native_CPU_fit_cache_replay_mask_epochs_and_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); values, empty, y = examples()
            data = FeatureBags(values, empty, {'synthetic': True})
            counter = Counter(); model = MeanMLPCPU(data, 'synthetic', root, counter)
            fit = np.arange(12); valid = np.asarray([12, 13]); targets = Targets(fit, y[fit])
            first = model.predict(targets, valid, 123)
            self.assertEqual(first['predictions'].shape, (2, 5))
            self.assertTrue(np.isfinite(first['predictions']).all())
            self.assertTrue((first['predictions'] >= 0).all() and (first['predictions'] <= 100).all())
            self.assertEqual(first['inner_epochs'].__len__(), 2)
            self.assertTrue(1 <= first['selected_epochs'] <= 25)
            self.assertGreater(counter.fits, 0)
            records = [torch.load(p, map_location='cpu', weights_only=False) for p in (root / 'fits').glob('*/complete.pt')]
            self.assertEqual(counter.fits, len(records))
            for record in records:
                signature = record['signature']
                self.assertEqual(signature['device'], 'cpu')
                self.assertTrue(set(signature['fit']) <= set(fit))
                self.assertTrue(set(signature['stop'] or []) <= set(fit))
                self.assertFalse(set(signature['fit']) & set(signature['stop'] or []))
                self.assertEqual(record['normalizer']['fit_indices'], signature['fit'])
                np.testing.assert_array_equal(record['training_label_mask'], np.isfinite(y[signature['fit']]))
            audit = audit_cpu_components({'synthetic': model}, y)
            self.assertEqual(audit['actual_contexts_verified'], 1)
            self.assertEqual(audit['actual_unique_CPU_checkpoints_verified'], len(records))
            final_path = Path(first['model_path'])
            saved = torch.load(final_path, map_location='cpu', weights_only=False)
            corrupted = copy.deepcopy(saved); corrupted['training_label_mask'][0, 0] = ~corrupted['training_label_mask'][0, 0]
            torch.save(corrupted, final_path)
            with self.assertRaises(ProtocolViolation):
                audit_cpu_components({'synthetic': model}, y)
            torch.save(saved, final_path)
            # Reconstruct the entire semantic_fold from exact saved native fits:
            # zero new fitting is permitted, not merely a result.pt shortcut.
            shutil.rmtree(root / 'contexts')
            model.budget = NoNewFits()
            changed = y.copy(); changed[12:] = 9999.
            second = model.predict(Targets(fit, changed[fit]), valid, 123)
            np.testing.assert_array_equal(first['predictions'], second['predictions'])
            np.testing.assert_array_equal(first['fixed_candidate_calibration'], second['fixed_candidate_calibration'])
            self.assertEqual(first['inner_epochs'], second['inner_epochs'])
            self.assertEqual(first['selected'], second['selected'])
            self.assertFalse(torch.cuda.is_initialized())
            # A fresh verifier process starts with different thread defaults.
            # The procedure must restore its fixed CPU execution settings.
            shutil.rmtree(root / 'contexts')
            code = '''import sys,json,numpy as np,torch
from pathlib import Path
from experiments.research.diagnostics.test_mean_mlp_cpu import examples
from experiments.research.native import FeatureBags
from experiments.research.jobs.mean_mlp_cpu import MeanMLPCPU
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.protocol import Targets
values,empty,y=examples();root=Path(sys.argv[1])
model=MeanMLPCPU(FeatureBags(values,empty,{'synthetic':True}),'synthetic',root,NoNewFits())
result=model.predict(Targets(np.arange(12),y[:12]),np.asarray([12,13]),123)
np.save(root/'fresh_process_predictions.npy',result['predictions'])
assert torch.get_num_threads()==4 and not torch.cuda.is_initialized()
'''
            env = dict(os.environ); env['OMP_NUM_THREADS'] = '1'; env['OPENBLAS_NUM_THREADS'] = '1'
            subprocess.run([sys.executable, '-c', code, str(root)], env=env, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            np.testing.assert_array_equal(first['predictions'], np.load(root / 'fresh_process_predictions.npy'))

    def test_missing_native_fit_is_rejected_by_verifier_without_training(self):
        with tempfile.TemporaryDirectory() as folder:
            values, empty, y = examples()
            model = MeanMLPCPU(FeatureBags(values, empty, {'synthetic': True}),
                               'synthetic', Path(folder), NoNewFits())
            with self.assertRaises(ProtocolViolation):
                model.predict(Targets(np.arange(12), y[:12]), np.asarray([12]), 123)
            self.assertFalse(list(Path(folder).glob('fits/*/complete.pt')))
            self.assertFalse(torch.cuda.is_initialized())

    def test_prediction_overlap_is_rejected_before_native_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            values, empty, y = examples()
            model = MeanMLPCPU(FeatureBags(values, empty, {'synthetic': True}),
                               'synthetic', Path(folder), NoNewFits())
            with self.assertRaises(ProtocolViolation):
                model.predict(Targets(np.arange(12), y[:12]), np.asarray([0]), 123)
            self.assertFalse(list(Path(folder).glob('fits/*/complete.pt')))


if __name__ == '__main__':
    unittest.main()
