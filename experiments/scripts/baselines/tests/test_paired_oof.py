import unittest
import numpy as np

from baselines.paired_oof import bootstrap_delta,metrics,paired_tables


class PairedAuthorErrorTests(unittest.TestCase):
    def test_masked_zero_targets_and_fold_weighting_match_pooled_metric(self):
        y=np.arange(100,dtype=float).reshape(20,5); y[0,0]=0; y[1,1]=np.nan
        a=np.nan_to_num(y)+4; b=np.nan_to_num(y)+2; folds=np.repeat(np.arange(5),4)
        authors,by_fold,leave=paired_tables(y,a,b,folds)
        self.assertEqual(authors.n_observados.sum(),99)
        np.testing.assert_allclose(authors.delta_MSE_autor,-12)
        np.testing.assert_allclose(by_fold[['MEDIA','GLOBAL']],-2)
        np.testing.assert_allclose(leave[['MEDIA','GLOBAL']],-2)
        self.assertAlmostEqual(metrics(y,b)[-1]-metrics(y,a)[-1],-2)

    def test_bootstrap_is_paired_reproducible_and_preserves_complete_author_traits(self):
        y=np.arange(100,dtype=float).reshape(20,5); y[2,1]=np.nan
        a=np.nan_to_num(y)+4; b=np.nan_to_num(y)+2; folds=np.repeat(np.arange(5),4)
        table,samples=bootstrap_delta(y,a,b,folds,resamples=200,seed=42)
        _,again=bootstrap_delta(y,a,b,folds,resamples=200,seed=42)
        np.testing.assert_array_equal(samples,again)
        np.testing.assert_allclose(samples,-2)
        self.assertTrue((table.IC95_superior<0).all())

    def test_rounding_only_differences_are_classified_as_ties(self):
        y=np.arange(100,dtype=float).reshape(20,5); folds=np.repeat(np.arange(5),4)
        a=y+4; b=a+1e-14
        authors,_,_=paired_tables(y,a,b,folds)
        self.assertTrue((authors.estado=='empate').all())


if __name__=='__main__': unittest.main()
