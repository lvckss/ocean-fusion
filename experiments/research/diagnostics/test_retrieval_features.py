from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests.test_semantic_mil import ToyBags
from experiments.research.auxiliary import DocumentView
from experiments.research.jobs.count_documents import CountDocumentView
from experiments.research.jobs.retrieval_features import checked_rows,exact_grams
from experiments.research.protocol import ProtocolViolation
from experiments.research.selection import selected_moments


class RetrievalFeatureTests(unittest.TestCase):
    def test_exact_reference_Grams_fit_only_IDF_and_corrupt_count_rejection(self):
        texts=['alpha beta gamma delta','beta alpha delta gamma','gamma alpha beta delta',
            'delta alpha beta gamma','alpha gamma beta delta','beta gamma alpha delta',
            'foreign unseen vocabulary gamma','completely heldout beta']
        fit=np.arange(6);valid=np.arange(6,8)
        with tempfile.TemporaryDirectory() as folder:
            for kind in ('words','chars'):
                reference=DocumentView(texts,kind);cached=CountDocumentView(texts,kind,Path(folder)/kind)
                proof=exact_grams(reference,cached,fit,valid)
                self.assertTrue(proof['original_training_Gram_bitexact'])
                # Heldout vocabulary and frequency cannot alter the fitted
                # representation, including discovery order and IDF.
                changed=texts[:6]+['newholdoutword '*1000]*2
                other=CountDocumentView(changed,kind,Path(folder)/(kind+'-changed'))
                A,_,p=cached.fold_features(fit,valid);B,_,q=other.fold_features(fit,valid)
                self.assertEqual(p,q)
                np.testing.assert_array_equal((A@A.T).toarray(),(B@B.T).toarray())
                path=Path(folder)/kind/'first_positions.npy';positions=np.load(path);positions[:]=0;np.save(path,positions)
                with self.assertRaises(ProtocolViolation):CountDocumentView(texts,kind,Path(folder)/kind)

    def test_author_owned_selected_moments_and_foreign_duplicate_or_source_rejection(self):
        bag=ToyBags();selection=dict(source=bag.source,label_free=True,maximum_posts=32,
            rows=[bag.rows(i).tolist() for i in range(len(bag.authors))])
        rows=checked_rows(selection,bag);mean,second,counts=selected_moments(bag,rows)
        np.testing.assert_array_equal(counts,bag.counts)
        for author,indices in enumerate(rows):
            values=np.asarray(bag.X[indices],np.float64)
            if len(values):
                np.testing.assert_array_equal(mean[author],values.mean(0))
                np.testing.assert_array_equal(second[author],(values*values).mean(0))
            else:self.assertFalse(mean[author].any())
        altered=dict(selection,rows=[r.copy() for r in selection['rows']])
        altered['rows'][1]=[int(bag.rows(2)[0])]
        with self.assertRaises(ProtocolViolation):checked_rows(altered,bag)
        altered=dict(selection,rows=[r.copy() for r in selection['rows']])
        altered['rows'][2][1]=altered['rows'][2][0]
        with self.assertRaises(ProtocolViolation):checked_rows(altered,bag)
        with self.assertRaises(ProtocolViolation):checked_rows(dict(selection,source='another_encoder'),bag)


if __name__=='__main__':unittest.main()
