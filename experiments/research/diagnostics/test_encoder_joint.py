from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.model_selection import KFold

from bigfive.models import rmse_by_trait
from experiments.research.jobs.encoder_joint import JointEncoderSearch
from experiments.research.protocol import Targets,ProtocolViolation


class FixedFeatureProcedure:
    """Label-free fixed predictions test selection algebra, not neural accuracy."""
    def __init__(self,features,offsets,identity,per_trait=False):
        self.features=features;self.offsets=offsets;self.identity=identity;self.per_trait=per_trait
        self.calls=0

    def predict(self,targets,valid,seed):
        targets.assert_predict(valid);self.calls+=1
        D=np.stack([self.features[targets.ids]+v for v in self.offsets],1)
        assignment=np.full(len(targets.ids),-1,dtype=int)
        for fold,(_,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(targets.ids)):
            assignment[heldout]=fold
        scores=np.asarray([rmse_by_trait(targets.values,D[:,j]) for j in range(len(self.offsets))])
        selected=scores.argmin(0) if self.per_trait else int(scores.mean(1).argmin())
        offset=np.asarray(self.offsets)[selected]
        return dict(predictions=self.features[valid]+offset,selected=selected.tolist() if self.per_trait else selected,
            fixed_candidate_calibration=D,meta_folds=assignment,fit_audit=targets.audit())


class EncoderJointTests(unittest.TestCase):
    def test_exact_joint_selection_cache_and_excluded_label_scope(self):
        features=np.full((48,5),40.)
        y=features[:36]+np.asarray([0,5,10,0,5]);y[0,0]=0.;y[1,2]=np.nan
        scope=Targets(np.arange(36),y)
        a=FixedFeatureProcedure(features,[0.,5.,10.],'ridge',True)
        b=FixedFeatureProcedure(features,[0.,5.],'neural')
        with tempfile.TemporaryDirectory() as folder:
            learner=JointEncoderSearch([a,b],Path(folder));valid=np.arange(36,48)
            result=learner.predict(scope,valid,123)
            self.assertEqual(result['architecture_selected'],0)
            self.assertEqual(result['selected'],[0,1,2,0,1])
            np.testing.assert_array_equal(result['predictions'],features[valid]+np.asarray([0,5,10,0,5]))
            self.assertEqual((a.calls,b.calls),(1,1))
            learner.predict(scope,valid,123)
            self.assertEqual((a.calls,b.calls),(1,1))
            # Outer labels have no API into this selection; changed train
            # labels legitimately invalidate cache and repeat the inner search.
            altered=Targets(scope.ids,np.nan_to_num(y)+1)
            learner.predict(altered,valid,123)
            self.assertEqual((a.calls,b.calls),(2,2))
            with self.assertRaises(ProtocolViolation):learner.predict(scope,[1,40],123)

    def test_mismatched_inner_folds_are_rejected(self):
        features=np.full((24,5),50.);scope=Targets(np.arange(18),features[:18])
        p=FixedFeatureProcedure(features,[0.,1.],'broken')
        original=p.predict
        def broken(*args):
            result=original(*args);result['meta_folds'][:]=0;return result
        p.predict=broken
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ProtocolViolation):JointEncoderSearch([p],folder).predict(scope,np.arange(18,24),42)


if __name__=='__main__':unittest.main()
