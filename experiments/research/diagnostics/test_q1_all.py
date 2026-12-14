from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.research.jobs.q1_all import accepted_inventory, build_components
from experiments.research.jobs.q1_bfi2 import candidates, SharedPointTabular
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.protocol import Targets, DependencyBlocked, ProtocolViolation, SPEC
from experiments.research.questionnaires import response_candidates


class Counter:
    def __init__(self):
        self.fits = 0

    def charge(self, **increments):
        self.fits += increments.get('fits', 0)

    def measured(self, device):
        return nullcontext()


class AllInventoryQ1Tests(unittest.TestCase):
    def test_all77_keeps_exact_original44_and_eight_families_plus_controls(self):
        rng = np.random.default_rng(216)
        # These are explicitly synthetic numerical blocks, not missing actual
        # author answers. Real input_blocks refuses any incomplete producer.
        blocks = {name: rng.normal(size=(30, 7)) for name in (
            'rome-mbti60__raw','ipip50__raw','ipip50__aggregate',
            'bfi2-60__raw','bfi2-60__aggregate','luar_mean','coverage')}
        blocks['bfi2-60__raw'][0, 0] = np.nan
        grids = json.loads(SPEC.read_text())['grids']
        all77 = response_candidates(blocks, grids)
        bfi44 = candidates(grids)
        self.assertEqual(len(all77), 77)
        self.assertEqual([c.as_dict() for c in all77 if c.name.startswith('bfi2-60-')],
                         [c.as_dict() for c in bfi44])
        empty = np.zeros(30, dtype=bool)
        y = rng.uniform(0, 100, size=(24, 5)); y[0,0] = 0; y[1,1] = np.nan
        scope = Targets(np.arange(24), y); valid = np.arange(24,30)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            study = SimpleNamespace(study=root, spec={'grids':grids})
            count = Counter()
            first = SharedPointTabular(blocks, [bfi44[0]], root/'old',
                root/'numerical_q1_bfi2_v5/point', budget=count, empty=empty)
            reference = first.fixed(scope, valid, bfi44[0], 123)
            self.assertEqual(count.fits, 1)
            components = build_components(study, blocks, root/'new', empty, NoNewFits())
            self.assertEqual(len(components), 10)
            self.assertEqual(len(components['Q1-all77-selector'].candidates), 77)
            reused = components['Q1-all77-selector'].fixed(scope, valid, bfi44[0], 123)
            np.testing.assert_array_equal(reference['predictions'], reused['predictions'])
            self.assertEqual(count.fits, 1)
            # A changed target mask cannot use the old cached point.
            with self.assertRaises(ProtocolViolation):
                components['Q1-all77-selector'].fixed(Targets(scope.ids, np.nan_to_num(y)), valid, bfi44[0], 123)

    def test_missing_native_acceptance_never_becomes_fabricated_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('ipip50','rome-mbti60'):
                with self.assertRaises(DependencyBlocked):
                    accepted_inventory(Path(folder), name, 'train')


if __name__ == '__main__':
    unittest.main()
