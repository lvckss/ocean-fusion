import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from baselines import estilo_v3 as model
from baselines.common import SEMILLA
from features.estilo_dataset import COLUMNS
from features.estilo_v3 import VARIANTS


class CorrectedCorpusProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        rng=np.random.default_rng(1288); X=rng.normal(size=(42,85)); X[0]=0
        self.y=rng.uniform(0,100,(36,5)); self.y[1,0]=0; self.y[2,1]=np.nan
        self.ctx={'matrices':{v:X.copy() for v in VARIANTS},'empty':np.arange(42)==0,
                  'cache':Path(self.tmp.name),'signature':{'test':True},'feature_source':{'test':True}}

    def test_masked_ridge_matches_sklearn_and_variant_is_applied(self):
        fit=np.arange(25); valid=np.arange(25,30); name='estilo_all85_ridge'; selected=np.array([0,2,4,5,6])
        pred,record=model.fit_predict(self.ctx,name,self.y,fit,valid,selected,True)
        X=self.ctx['matrices']['original']; scale=StandardScaler().fit(X[fit])
        for j in range(5):
            observed=np.isfinite(self.y[fit,j]); ridge=Ridge(alpha=model.ALPHAS[selected[j]],solver='svd')
            ridge.fit(scale.transform(X[fit[observed]]),self.y[fit[observed],j])
            np.testing.assert_allclose(pred[:,j],np.clip(ridge.predict(scale.transform(X[valid])),0,100),atol=1e-8)
        np.testing.assert_allclose(model.predict_model(self.ctx,record,valid),pred,atol=1e-8)
        self.ctx['matrices']['markers'][valid]*=10
        altered,_=model.fit_predict(self.ctx,'estilo_all85_markers_control_ridge',self.y,fit,valid,selected)
        self.assertGreater(abs(pred-altered).max(),1)

    def test_reserved_labels_do_not_affect_family_selection_and_meta_predictions(self):
        indices=np.arange(30); seed=SEMILLA
        heldout=list(model.KFold(3,shuffle=True,random_state=seed).split(indices))[0][1]
        changed=self.y.copy(); changed[heldout]=100-self.y[heldout]
        X=self.ctx['matrices']['original'][:36]; K=X@X.T
        base={'kind':'roberta','encoder':{'K_train':K,'empty_train':self.ctx['empty'][:36],'manifest_source':{'test':True}},
              'cv_cache':Path(self.tmp.name)/'lexical'}
        with patch.object(model,'lexical_base',return_value=base),patch.object(model,'FAMILIES',['estilo_writing19_ridge','estilo_lexical66_ridge']):
            a=model.calibration(self.ctx,self.y,indices,seed)
            b=model.calibration(self.ctx,changed,indices,seed)
        np.testing.assert_array_equal(a[0][heldout],b[0][heldout])
        self.assertEqual([r for r in a[2] if r['meta_fold']==0],[r for r in b[2] if r['meta_fold']==0])

    def test_native_validation_shap_explains_raw_predictions_and_empty_policy(self):
        fit=np.arange(25); valid=np.array([0,26,27,28]); name='estilo_writing19_catboost'
        cfg={**model.configurations(model.SPECS[name])[0],'iterations':5}
        with patch.object(model,'configurations',return_value=[cfg]):
            pred,record=model.fit_predict(self.ctx,name,self.y,fit,valid,np.zeros(5,int),True)
        shap,correction=model.validation_shap(self.ctx,record,valid)
        self.assertEqual(shap.shape,(4,5,86))
        np.testing.assert_allclose(shap.sum(2)+correction,pred,atol=1e-8)
        np.testing.assert_array_equal(shap[0,:,:85],np.zeros((5,85)))
        np.testing.assert_allclose(shap[0,:,-1],np.nanmean(self.y[fit],axis=0))
        missing=[COLUMNS.index(c) for c in model.GROUPS['lexical66']]
        self.assertFalse(shap[:,:,missing].any())
        np.testing.assert_allclose(model.predict_model(self.ctx,record,valid),pred,atol=1e-9)

    def test_no_mbti_group_contains_writing_and_excludes_exactly_nine_columns(self):
        removed=set(COLUMNS)-set(model.GROUPS['all76_no_mbti'])
        self.assertEqual(len(removed),9)
        self.assertIn('a_mbti',removed)
        self.assertTrue(set(model.GROUPS['writing19']).issubset(model.GROUPS['all76_no_mbti']))
        self.assertEqual(len(model.MODELS),len(set(model.MODELS)))

    def test_fixed_fusion_registers_its_family_inside_worker(self):
        from baselines import estilo_v3_suite as suite
        previous=model.GROUP_FUSIONS.pop(suite.FIXED85,None)
        try:
            ctx={'root':Path(self.tmp.name)}
            def checked(context,name):
                self.assertEqual(model.GROUP_FUSIONS[name],'estilo_all85_catboost')
                return 'fixed-family'
            with patch.object(model,'context',return_value=ctx),patch.object(model,'run_fusion',side_effect=checked):
                self.assertEqual(suite.fuse_one(suite.FIXED85,Path(self.tmp.name)),'fixed-family')
        finally:
            if previous is not None: model.GROUP_FUSIONS[suite.FIXED85]=previous


if __name__=='__main__':
    unittest.main()
