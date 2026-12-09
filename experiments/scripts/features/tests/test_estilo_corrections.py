import unittest
import numpy as np

from features import estilo
from features.estilo_dataset import COLUMNS
from features.estilo_v3 import corrected_vectors


class EstiloCorrectionTests(unittest.TestCase):
    def test_lexical_fix_removes_false_prefixes_and_recognizes_hearts(self):
        d = 'assessment hello ass fucking <3'
        original = np.array(list(estilo.features(d,1).values()))
        v = corrected_vectors(d,original)
        np.testing.assert_array_equal(v['original'], original)
        self.assertAlmostEqual(v['regex'][COLUMNS.index('a_swear')], 2/5)
        self.assertAlmostEqual(v['regex'][COLUMNS.index('b_love')], 1/5)
        changed = {COLUMNS[i] for i in np.flatnonzero(v['regex'] != original)}
        self.assertEqual(changed, {'a_swear','b_love'})

    def test_tokenization_changes_rates_and_does_not_change_raw_character_stats(self):
        d = 'happy,happy! I <URL> <USER>'
        original = np.array(list(estilo.features(d,1).values()))
        v = corrected_vectors(d,original)
        self.assertAlmostEqual(v['tokenization'][COLUMNS.index('a_posemo')], 2/5)
        self.assertEqual(v['tokenization'][COLUMNS.index('excl')], original[COLUMNS.index('excl')])
        self.assertEqual(v['markers'][COLUMNS.index('url')], 1)
        lowered = estilo.features(d.replace('<URL>','<url>').replace('<USER>','<user>'),1)
        self.assertAlmostEqual(v['markers'][COLUMNS.index('caps')], lowered['caps'])
        self.assertAlmostEqual(v['markers'][COLUMNS.index('allcaps')], lowered['allcaps'])

    def test_empty_authors_all_variants_finite_zero_and_repeat_invariance(self):
        for vector in corrected_vectors('',np.array(list(estilo.features('',0).values()))).values():
            self.assertTrue(np.isfinite(vector).all()); self.assertFalse(vector.any())
        a = 'happy,happy <3 assessment'
        b = a+' '+a
        va = corrected_vectors(a,np.array(list(estilo.features(a,1).values())))['combined']
        vb = corrected_vectors(b,np.array(list(estilo.features(b,2).values())))['combined']
        for feature in ['a_posemo','a_swear','b_love']:
            self.assertAlmostEqual(va[COLUMNS.index(feature)], vb[COLUMNS.index(feature)])


if __name__ == '__main__':
    unittest.main()
