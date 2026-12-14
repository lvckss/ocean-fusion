from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np

from experiments.research.diagnostics.test_fixed_fusion_proof import Mean
from experiments.research.jobs.kernels import FixedJoint
from experiments.research.jobs.fixed_fusion import FixedFusion
from experiments.research.jobs.kernels_zero_mbti import verify_late_contexts
from experiments.research.protocol import ProtocolViolation
from experiments.research.tabular import nested_outer


class ZeroM4LateVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);self.root=root
        rng=np.random.default_rng(42);self.y=rng.uniform(10,90,(25,5));self.y[0,0]=0;self.y[1,2]=np.nan
        self.folds=np.arange(25)%5
        self.late={name:Mean(shift) for name,shift in zip(('words','chars','style','mbti'),(0,5,-5,2))}
        self.components={}
        for mode in ('global','trait'):
            p=FixedJoint(self.late,root/'late-fusion',mode);self.components['F0-'+mode]=p
            nested_outer(p,self.y,self.folds,root/('individual-'+mode))
            nested_outer(FixedFusion(Mean(0),p,root/('complement-'+mode),'global'),
                self.y,self.folds,root/('paired-'+mode))

    def test_all_actual_outer_and_meta_late_weights_are_reproduced(self):
        proof=verify_late_contexts(self.components,self.late,self.y,self.folds)
        self.assertEqual(proof['actual_late_weight_contexts_verified'],40)
        self.assertEqual(proof['actual_complete_late_branch_crossfits_verified'],480)
        self.assertEqual(proof['new_regressor_fits'],0)

    def test_tampered_late_weights_are_rejected(self):
        path=next((self.root/'late-fusion').glob('*.joblib'))
        record=joblib.load(path);record['result']['weights']['weights'][0,0]+=.01;joblib.dump(record,path)
        with self.assertRaises(ProtocolViolation):verify_late_contexts(self.components,self.late,self.y,self.folds)


if __name__=='__main__':unittest.main()
