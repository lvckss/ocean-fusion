import tempfile
import unittest
import numpy as np
from experiments.research.composition import ProcedureSelector,JointFusion,marginal_suite
from experiments.research.protocol import Targets,digest

class Branch:
    def __init__(self,x,which):self.x=x;self.which=which;self.identity=digest({'which':which});self.scopes=[]
    def predict(self,targets,valid,seed):
        targets.assert_predict(valid);self.scopes.append((set(targets.ids),set(valid)))
        A=np.c_[np.ones(len(targets.ids)),self.x[targets.ids,self.which]]
        B=np.c_[np.ones(len(valid)),self.x[valid,self.which]]
        weights=np.linalg.lstsq(A,targets.values,rcond=None)[0]
        return {'predictions':np.clip(B@weights,0,100),'fit_audit':targets.audit()}

class CompositionTests(unittest.TestCase):
    def test_simultaneous_fusion_keeps_complementary_weak_branches_and_excludes_all_heldout_targets(self):
        rng=np.random.default_rng(312);X=rng.normal(size=(48,2));y=np.repeat((50+8*X[:,0]+2*X[:,1])[:,None],5,1)
        fit=np.arange(36);valid=np.arange(36,48)
        with tempfile.TemporaryDirectory() as d:
            a,b=Branch(X,[0]),Branch(X,[1]);fusion=JointFusion({'base':a,'weak':b},d,margin=0)
            first=fusion.predict(Targets(fit,y[fit]),valid,123)
            y[valid]=0
            other=fusion.predict(Targets(fit,y[fit]),valid,123)
            np.testing.assert_array_equal(first['predictions'],other['predictions'])
            self.assertTrue(all(not left&right and not left&set(valid) for left,right in a.scopes+b.scopes))
            self.assertIn('weak',fusion.branches)
    def test_selector_uses_crossfit_full_procedures_and_cache_identity(self):
        rng=np.random.default_rng(7);X=rng.normal(size=(36,2));y=np.repeat((50+3*X[:,1])[:,None],5,1)
        with tempfile.TemporaryDirectory() as d:
            choices={'a':Branch(X,[0]),'b':Branch(X,[1])}
            selector=ProcedureSelector(choices,d);record=selector.predict(Targets(np.arange(27),y[:27]),np.arange(27,36),77)
            self.assertEqual(record['procedure_selected'],'b')
            self.assertEqual(len(record['selection_scopes']),3)
            self.assertEqual(set(marginal_suite(choices['a'],{'b':choices['b']},d)),{'base','b','base+b','joint'})

if __name__=='__main__':unittest.main()
