import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.research.auxiliary import DocumentView
from experiments.research.jobs.cached_core import CachedStudy, accepted_record, lineage, prerequisite
from experiments.research.jobs.count_documents import CountDocumentView
from experiments.research.methods import ridge_candidates
from experiments.research.protocol import DependencyBlocked, ProtocolViolation, file_hash


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class CachedCoreTests(unittest.TestCase):
    def parent_example(self, root):
        parent = root / 'parent'; child = root / 'child'
        write(parent / 'manifest.json', {'protected': {'source': 'frozen'}})
        receipt = parent / 'phases/P03/receipt.json'
        write(receipt, {'phase': 'P03', 'complete': True})
        write(parent / 'state.json', {'done': {'p03': {'evidence_sha256': file_hash(receipt)}}})
        write(child / 'state.json', {'done': {}})
        write(child / 'parent_contract.json', {'run': str(parent),
              'manifest_sha256': file_hash(parent / 'manifest.json')})
        return parent, child, receipt

    def test_dependency_is_original_accepted_receipt_without_copying_done_state(self):
        with tempfile.TemporaryDirectory() as folder:
            parent, child, path = self.parent_example(Path(folder))
            origin, actual, _, record = accepted_record(child, 'P03')
            self.assertEqual(origin, parent); self.assertEqual(actual, path)
            self.assertTrue(record['complete'])
            self.assertEqual(prerequisite(child, 'P04')['p03']['run'], str(parent))
            self.assertEqual(json.loads((child / 'state.json').read_text())['done'], {})
            write(parent / 'state.json', {'done': {}})
            with self.assertRaises(DependencyBlocked):
                accepted_record(child, 'P03')

    def test_changed_receipt_parent_source_or_cycle_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            parent, child, path = self.parent_example(Path(folder))
            write(path, {'phase': 'P03', 'complete': False})
            with self.assertRaises(ProtocolViolation):
                accepted_record(child, 'P03')
            write(parent / 'manifest.json', {'changed_source': True})
            with self.assertRaises(ProtocolViolation):
                list(lineage(child))
            write(child / 'parent_contract.json', {'run': str(child),
                  'manifest_sha256': file_hash(child / 'state.json')})
            # A changed or cyclic link must fail before a receipt is used.
            write(child / 'manifest.json', json.loads((child / 'state.json').read_text()))
            with self.assertRaises(ProtocolViolation):
                list(lineage(child))

    def setup_views(self, folder):
        texts = ['common alpha beta gamma', 'common alpha beta gamma',
                 'common alpha beta gamma', 'common alpha beta',
                 'common beta gamma', 'common alpha gamma',
                 'foreign author word', 'another heldout token']
        view = CountDocumentView(texts, 'words', folder / 'autodesc_document_counts_v5/selected/words')
        study = CachedStudy.__new__(CachedStudy)
        study.study = folder; study.run = folder / 'run'; study.cache = folder / 'numeric'; study.current = 'P04'
        study._exact_texts = {'selected': texts, 'matched': ['control text'] * len(texts)}
        study._exact_count_hashes = {'selected/words': file_hash(view.directory / 'manifest.json')}
        study._cached_views = {}
        return study, texts, view

    def test_cached_pipeline_view_preserves_reference_identity_and_exact_train_gram(self):
        with tempfile.TemporaryDirectory() as folder:
            study, texts, _ = self.setup_views(Path(folder))
            reference = DocumentView(texts, 'words')
            choices = ridge_candidates('autodesc', ['words'], [1.])
            procedure = study.tabular({'words': reference}, choices, 'P04/tfidf/autodesc')
            reused = procedure.blocks['words']
            self.assertIsInstance(reused, CountDocumentView)
            self.assertEqual(reused.signature, reference.signature)
            fit = np.asarray([5, 1, 4, 0, 3, 2]); valid = np.asarray([6, 7])
            a, b, audit = reference.fold_features(fit, valid)
            c, d, reused_audit = reused.fold_features(fit, valid)
            self.assertEqual(audit, reused_audit)
            np.testing.assert_array_equal((a @ a.T).toarray(), (c @ c.T).toarray())
            np.testing.assert_array_equal((b @ a.T).toarray(), (d @ c.T).toarray())

    def test_missing_or_changed_count_cache_fails_without_regeneration(self):
        with tempfile.TemporaryDirectory() as folder:
            study, texts, view = self.setup_views(Path(folder))
            manifest = view.directory / 'manifest.json'
            manifest.unlink()
            with self.assertRaises(ProtocolViolation):
                study.tabular({'words': DocumentView(texts, 'words')}, ridge_candidates('a', ['words'], [1.]), 'P04/tfidf/autodesc')
            self.assertFalse(manifest.exists())
            write(manifest, {'changed': True})
            with self.assertRaises(ProtocolViolation):
                study.tabular({'words': DocumentView(texts, 'words')}, ridge_candidates('a', ['words'], [1.]), 'P04/tfidf/autodesc')

    def test_descendant_phase_reuses_the_same_predecessor_text_transform(self):
        with tempfile.TemporaryDirectory() as folder:
            study, texts, _ = self.setup_views(Path(folder)); study.current = 'P05'
            procedure = study.tabular({'words': DocumentView(texts, 'words')},
                ridge_candidates('autodesc', ['words'], [1.]), 'P04/tfidf/autodesc')
            self.assertIsInstance(procedure.blocks['words'], CountDocumentView)


if __name__ == '__main__':
    unittest.main()
