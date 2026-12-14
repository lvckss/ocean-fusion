"""Known mixtures, missing labels, convex constraints and fold-local reuse."""

import copy
import hashlib
import unittest

import numpy as np

from bigfive.fusion import fit_convex_fusion, predict_convex_fusion
from bigfive.models import convex_weights, rmse_by_trait
from experiments.joint_fusion.run import (PRIMITIVES,bootstrap_scores,checked_calibration,
                                         effective_weights)


class JointFusionTests(unittest.TestCase):
    def test_exact_trait_mixture_recovery_with_missing_labels(self):
        rng=np.random.default_rng(42);X=rng.uniform(5,95,(160,6,5))
        W=rng.dirichlet(np.ones(6),size=5)
        y=np.einsum('nbt,tb->nt',X,W);y[::7,2]=np.nan;y[::11,0]=np.nan
        model=fit_convex_fusion(y,X,'trait')
        np.testing.assert_allclose(model['weights'],W,atol=1e-8,rtol=0)
        mask=np.isfinite(y)
        np.testing.assert_allclose(predict_convex_fusion(model,X)[mask],y[mask],atol=1e-7,rtol=0)

    def test_global_mixture_recovery_and_equal_weights_across_traits(self):
        rng=np.random.default_rng(18);X=rng.uniform(0,100,(80,4,5));w=np.array([.5,.1,.3,.1])
        y=np.einsum('nbt,b->nt',X,w);y[3,1]=np.nan
        model=fit_convex_fusion(y,X,'global')
        np.testing.assert_allclose(model['weights'],np.tile(w,(5,1)),atol=1e-8,rtol=0)

    def test_two_branch_trait_weights_match_previous_fusion(self):
        rng=np.random.default_rng(1);X=rng.uniform(0,100,(70,2,5));y=rng.uniform(0,100,(70,5))
        y[0,0]=0;y[2,1]=np.nan
        expected=convex_weights(y,X[:,0],X[:,1])
        actual=fit_convex_fusion(y,X,'trait')['weights']
        np.testing.assert_allclose(actual[:,1],expected,atol=1e-8,rtol=0)

    def test_duplicate_branches_and_boundary_optimum_are_safe(self):
        rng=np.random.default_rng(9);base=rng.uniform(0,100,(40,5))
        X=np.stack([base,base,np.zeros_like(base)],axis=1)
        for mode in ['global','trait']:
            record=fit_convex_fusion(base,X,mode)
            np.testing.assert_allclose(predict_convex_fusion(record,X),base,atol=1e-7)
            self.assertTrue((record['weights']>=0).all())
            np.testing.assert_allclose(record['weights'].sum(1),1)
        record=fit_convex_fusion(np.zeros_like(base),X,'trait')
        np.testing.assert_allclose(record['weights'][:,2],1,atol=1e-8)

    def test_outer_label_changes_cannot_affect_fusion_fit(self):
        rng=np.random.default_rng(3);X=rng.uniform(0,100,(80,6,5));y=rng.uniform(0,100,(80,5))
        fit=np.arange(60);valid=np.arange(60,80);changed=y.copy();changed[valid]=100-changed[valid]
        for mode in ['global','trait']:
            a=fit_convex_fusion(y[fit],X[fit],mode);b=fit_convex_fusion(changed[fit],X[fit],mode)
            np.testing.assert_array_equal(a['weights'],b['weights'])
            np.testing.assert_array_equal(predict_convex_fusion(a,X[valid]),predict_convex_fusion(b,X[valid]))

    def test_frozen_current_anchor_expands_without_double_counting(self):
        rng=np.random.default_rng(43);X=rng.uniform(0,100,(35,7,5));style=rng.uniform(0,1,5);shared=rng.uniform(0,1,5)
        base=(1-style)*X[:,0]+style*X[:,1]
        current=(1-shared)*base+shared*X[:,3]  # primitive col 3 is LUAR Shared
        names=['base',*PRIMITIVES[2:]]
        direct=rng.dirichlet(np.ones(6),size=5)
        effective=effective_weights(direct,names,'current_shared',style,shared)
        A=np.stack([current,*[X[:,k] for k in range(2,7)]],axis=1)
        np.testing.assert_allclose(np.einsum('nbt,tb->nt',A,direct),np.einsum('nbt,tb->nt',X,effective),atol=1e-12)
        np.testing.assert_allclose(effective.sum(1),1,atol=1e-12)

    def test_calibration_reuse_checks_training_hash_selection_and_indices(self):
        rng=np.random.default_rng(99);y=rng.uniform(0,100,(40,5));fit=np.arange(40);valid=np.arange(40,50)
        fixed=rng.uniform(0,100,(40,2,5));scores=np.array([rmse_by_trait(y,fixed[:,c]) for c in range(2)])
        selected=int(scores.mean(1).argmin())
        record={'complete':True,'signature':{'fit':fit.tolist(),'valid':valid.tolist(),
                'training_labels_sha256':hashlib.sha256(y.tobytes()).hexdigest(),'seed':123,'code':'source','kind':'shared'},
                'fixed_candidate_calibration':fixed,'selected_candidate':selected,
                'calibration':fixed[:,selected],'search_scores':scores,'predictions':np.zeros((10,5))}
        np.testing.assert_array_equal(checked_calibration(record,y,fit,valid,123,'source'),fixed[:,selected])
        bad=copy.deepcopy(record);bad['signature']['fit'][0]=100
        with self.assertRaises(ValueError):checked_calibration(bad,y,fit,valid,123,'source')
        changed=y.copy();changed[0,0]=0
        with self.assertRaises(ValueError):checked_calibration(record,changed,fit,valid,123,'source')

    def test_bootstrap_preserves_paired_identity(self):
        rng=np.random.default_rng(0);y=rng.uniform(0,100,(30,5));y[2,1]=np.nan
        p=np.clip(np.nan_to_num(y)+rng.normal(size=(30,5)),0,100)
        result=bootstrap_scores(y,{'a':p,'b':p},np.arange(30)%5,50)
        np.testing.assert_array_equal(result['a']['mean'],result['b']['mean'])
        np.testing.assert_array_equal(result['a']['global'],result['b']['global'])


if __name__=='__main__':unittest.main()
