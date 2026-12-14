from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np

from experiments.research.jobs.joint_cpu import MemoizedBranch, make_suite, verify_joints
from experiments.research.protocol import ProtocolViolation, Targets
from experiments.research.tabular import nested_outer


class AuditedMean:
    def __init__(self, shift):
        self.shift = shift; self.identity = 'audited-mean-' + str(shift); self.calls = 0

    def predict(self, targets, valid, seed):
        targets.assert_predict(valid); self.calls += 1
        prediction = np.clip(np.nanmean(targets.values, axis=0) + self.shift, 0, 100)
        return dict(predictions=np.tile(prediction, (len(valid), 1)), fit_audit=targets.audit())


class JointCPUProofTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rng = np.random.default_rng(42)
        self.y = rng.uniform(10, 90, (25, 5)); self.y[0, 0] = 0; self.y[1, 2] = np.nan
        self.folds = np.arange(25) % 5
        self.branches = {('base' if i == 0 else 'branch-' + str(i)):
            MemoizedBranch(AuditedMean(i-5)) for i in range(12)}
        self.groups = {'A':list(self.branches)[1:5], 'B':list(self.branches)[5:9], 'C':list(self.branches)[9:]}
        self.suite, self.joints = make_suite(self.branches, self.groups, self.root)
        self.checked = {n:self.joints[n] for n in ('joint-global','joint-trait')}
        self.experiments = {}
        for name in self.checked:
            path = self.root / 'experiments' / name
            nested_outer(self.suite[name], self.y, self.folds, path)
            self.experiments[name] = dict(directory=str(path.relative_to(self.root)))

    def test_complete_reselected_contexts_large_joint_and_fit_label_cache_isolation(self):
        # Actual production graph keeps all weaker branches, individual and
        # group removals, including the >8-branch production solver path.
        self.assertEqual(len(self.suite), 42)
        for group, names in self.groups.items():
            actual = set(self.suite['without-group-' + group + '-global'].joint.branches)
            self.assertEqual(actual, set(self.branches) - set(names))
        result = verify_joints(self.branches, self.suite, self.checked, self.y,
            self.folds, self.root, self.experiments)
        self.assertEqual(result['actual_joint_outer_contexts_verified'], 10)
        self.assertEqual(result['actual_complete_tuned_branch_crossfits_verified'], 360)
        self.assertTrue(all(len(p.records) == 20 for p in self.branches.values()))
        branch = self.branches['base']; fit = np.flatnonzero(self.folds != 0); valid = np.flatnonzero(self.folds == 0)
        old = Targets(fit, self.y[fit]); first = branch.predict(old, valid, 20261126)
        calls = branch.procedure.calls
        branch.predict(old, valid, 20261126)
        self.assertEqual(branch.procedure.calls, calls)
        changed = self.y[fit].copy(); changed[0, 0] *= .5
        other = branch.predict(Targets(fit, changed), valid, 20261126)
        self.assertEqual(branch.procedure.calls, calls + 1)
        self.assertFalse(np.array_equal(first['predictions'], other['predictions']))
        with self.assertRaises(ProtocolViolation): branch.predict(old, fit[:1], 20261126)

    def test_actual_cached_joint_weight_corruption_is_rejected(self):
        path = next((self.root / 'joints/joint').glob('*.joblib'))
        record = joblib.load(path)
        record['result']['weights']['weights'][0, 0] += .01
        joblib.dump(record, path)
        with self.assertRaises(ProtocolViolation):
            verify_joints(self.branches, self.suite, self.checked, self.y,
                self.folds, self.root, self.experiments)


if __name__ == '__main__': unittest.main()
