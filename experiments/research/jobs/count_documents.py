"""Reuse stateless document counts while reproducing original TFIDF CSR order.

Frequency selection and IDF remain fit-local. First-occurrence positions are
also cached: the original training CSR follows training vocabulary discovery
order, which affects float32 sparse Gram accumulation. Sorting it differently
would prevent exact reuse of the existing kernels and model predictions.
"""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from experiments.autonomy.run import atomic
from experiments.research.auxiliary import DocumentView
from experiments.research.protocol import ProtocolViolation, array_hash, file_hash, digest


class CountDocumentView(DocumentView):
    def __init__(self, documents, kind, directory, budget=None):
        super().__init__(documents, kind)
        from experiments._compat import install
        install()
        from experiments.scripts.baselines import lexical
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        signature = {**self.signature, 'rows': len(documents),
            'adapter_sha256': file_hash(__file__), 'lexical_source_sha256': file_hash(lexical.__file__)}
        path = directory / 'manifest.json'
        if not path.exists():
            from contextlib import nullcontext
            with budget.measured('cpu') if budget else nullcontext():
                vectorizer = lexical.raw_count_vectorizer(kind)
                counts = vectorizer.fit_transform(documents).tocsr(); counts.sort_indices()
                positions = np.empty(counts.nnz, dtype=np.int32)
                analyzer = vectorizer.build_analyzer()
                for row, text in enumerate(documents):
                    first = {}
                    for token in analyzer(text):
                        column = vectorizer.vocabulary_[token]
                        if column not in first:
                            first[column] = len(first)
                    lo, hi = counts.indptr[row:row+2]
                    positions[lo:hi] = [first[int(column)] for column in counts.indices[lo:hi]]
                names = vectorizer.get_feature_names_out().tolist()
                sparse.save_npz(directory / 'counts.npz', counts)
                np.save(directory / 'first_positions.npy', positions)
                atomic(directory / 'feature_names.json', names)
                files = {name: file_hash(directory / name) for name in
                    ('counts.npz', 'first_positions.npy', 'feature_names.json')}
                atomic(path, {'signature': signature, 'shape': list(counts.shape), 'nnz': counts.nnz,
                    'files': files, 'frequency_or_IDF_fitted_globally': False,
                    'column_index_only': 'unfiltered deterministic lexical feature identities'})
                del vectorizer, counts, positions, names
        self.manifest = json.loads(path.read_text())
        if self.manifest['signature'] != signature or any(file_hash(directory / k) != v for k, v in self.manifest['files'].items()):
            raise ProtocolViolation('Stateless document counts/provenance changed')
        self.counts = sparse.load_npz(directory / 'counts.npz')
        self.positions = np.load(directory / 'first_positions.npy', mmap_mode='r')
        self.names = json.loads((directory / 'feature_names.json').read_text())
        if self.positions.shape != (self.counts.nnz,) or self.counts.shape[1] != len(self.names):
            raise ProtocolViolation('Document count/first-position dimensions changed')
        self.directory = directory

    def fold_features(self, fit, valid):
        from experiments.scripts.baselines.lexical import fold_tfidf
        _, B, columns, transformer = fold_tfidf(self.counts, fit, valid, min_df=3, max_features=200000)
        A = self.counts[fit][:, columns].astype(np.float32)
        local = np.full(self.counts.shape[1], -1, dtype=np.int32)
        local[columns] = np.arange(len(columns), dtype=np.int32)
        discovery = np.full(len(columns), -1, dtype=np.int32); seen = 0
        # Reconstruct the reference vectorizer's discovery order from FIT rows
        # only. Neither heldout frequency nor heldout token order enters it.
        for author in fit:
            lo, hi = self.counts.indptr[author:author+2]
            cols = local[self.counts.indices[lo:hi]]; selected = cols >= 0
            cols = cols[selected]; first = self.positions[lo:hi][selected]
            novel = discovery[cols] < 0; cols = cols[novel]; first = first[novel]
            order = np.argsort(first)
            discovery[cols[order]] = np.arange(seen, seen + len(cols), dtype=np.int32)
            seen += len(cols)
        if np.any(discovery < 0):
            raise ProtocolViolation('Training vocabulary discovery order incomplete')
        for row in range(A.shape[0]):
            lo, hi = A.indptr[row:row+2]; order = np.argsort(discovery[A.indices[lo:hi]])
            A.indices[lo:hi] = A.indices[lo:hi][order]
            A.data[lo:hi] = A.data[lo:hi][order]
        A.has_sorted_indices = False; A.has_canonical_format = False
        A = transformer.transform(A, copy=False)
        return A, B, {'fit_ids': list(map(int, fit)),
            'vocabulary_sha256': digest({self.names[int(c)]: i for i, c in enumerate(columns)}),
            'idf_sha256': array_hash(transformer.idf_)}
