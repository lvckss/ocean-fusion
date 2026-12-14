from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments._compat import install
install()
from baselines import estilo_v3 as native
from experiments.research.jobs.baseline_grid_reuse import GridReuseOriginal
from experiments.research.native import OriginalEnsemble
from experiments.research.protocol import Targets


class NativeGridReuseTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        rng=np.random.default_rng(42);X=rng.normal(size=(30,85));X[25]=0
        self.y=rng.uniform(10,90,(30,5));self.y[0,0]=0;self.y[1,2]=np.nan
        self.fit=np.arange(20);self.valid=np.arange(20,30)
        empty=np.zeros(30,dtype=bool);empty[25]=True
        self.ctx=dict(matrices={'original':X},empty=empty,cache=Path(temporary.name),
            signature={'synthetic_feature_version':1},feature_source={'sha256':'synthetic-fixed-matrix'})
        original=native.configurations
        # Two actual native configurations per family keep this CPU test small.
        # Research grids and native production code are not modified.
        patched=patch.object(native,'configurations',side_effect=lambda spec:original(spec)[:2])
        patched.start();self.addCleanup(patched.stop)
        self.adapter=GridReuseOriginal.__new__(GridReuseOriginal)
        self.adapter.native=native;self.adapter.selected_grid_hits=0;self.adapter.reused_family_searches=0

    def call_selected(self,family,y):
        choice=np.array([0,1,1,0,1])
        def parent(_,targets,valid,seed):
            targets.assert_predict(valid)
            return native.fit_predict(self.ctx,family,y,self.fit,valid,choice)[0]
        with patch.object(OriginalEnsemble,'predict',parent):
            return self.adapter.predict(Targets(self.fit,y[self.fit]),self.valid,20261126)

    def test_selected_grid_values_match_actual_native_refits_for_all_five_families(self):
        for family in native.FAMILIES:
            with self.subTest(family=family):
                grid=native.cached_grid(self.ctx,family,self.y,self.fit,self.valid)
                choice=np.array([0,1,1,0,1])
                original,_=native.fit_predict(self.ctx,family,self.y,self.fit,self.valid,choice)
                np.testing.assert_array_equal(original,grid[:,np.arange(5),choice])
                with patch.object(native,'_fit_predict',wraps=native._fit_predict) as train:
                    reused=self.call_selected(family,self.y)
                    self.assertEqual(train.call_count,0)
                np.testing.assert_array_equal(reused,original)
                np.testing.assert_array_equal(reused[5],np.nanmean(self.y[self.fit],axis=0))
        self.assertEqual(self.adapter.selected_grid_hits,5)

    def test_grid_cache_ignores_heldout_labels_but_rejects_changed_fit_labels_and_masks(self):
        family='estilo_all85_ridge'
        native.cached_grid(self.ctx,family,self.y,self.fit,self.valid)
        first=self.call_selected(family,self.y)
        heldout=self.y.copy();heldout[self.valid]=0
        with patch.object(native,'_fit_predict',wraps=native._fit_predict) as train:
            np.testing.assert_array_equal(first,self.call_selected(family,heldout))
            self.assertEqual(train.call_count,0)
        for change_mask in [False,True]:
            changed=self.y.copy();changed[0,0]=np.nan if change_mask else 50
            with patch.object(native,'_fit_predict',wraps=native._fit_predict) as train:
                actual=self.call_selected(family,changed)
                self.assertEqual(train.call_count,1)
            original,_=native.fit_predict(self.ctx,family,changed,self.fit,self.valid,np.array([0,1,1,0,1]))
            np.testing.assert_array_equal(actual,original)


if __name__=='__main__':unittest.main()
