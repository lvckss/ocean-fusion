#!/usr/bin/env python3
"""Fit word and character TF-IDF on training authors; transform held-out authors."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold


ROOT = Path(__file__).resolve().parents[1]
TRAITS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']
WORD_PATTERN = r"(?u)\b\w+(?:['’]\w+)*\b"


def read_authors(path, split):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'username', *TRAITS}.issubset(reader.fieldnames or []):
            raise ValueError(f'Invalid author columns: {path}')
        result = []
        for source_index, row in enumerate(reader):
            labels = [float(row[t]) if row[t] != '' else float('nan') for t in TRAITS]
            if any(not np.isnan(v) and not 0 <= v <= 100 for v in labels):
                raise ValueError(f'Invalid labels for {row["username"]}')
            if split == 'test' and not all(np.isnan(v) for v in labels):
                raise ValueError('Test labels must be absent')
            result.append({'username': row['username'], 'source_split': split,
                           'source_author_row': source_index, 'labels': labels})
    return result


def load_documents(posts_path, authors, progress=False):
    """One document per author, in the supplied author order, including empty ones."""
    usernames = [a['username'] for a in authors]
    if any(not u for u in usernames) or len(set(usernames)) != len(usernames):
        raise ValueError('Author names must be nonempty and unique across train and test')
    buckets = {u: [] for u in usernames}
    counts, words = Counter(), Counter()
    csv.field_size_limit(10**8)
    with Path(posts_path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'username', 'body'}.issubset(reader.fieldnames or []):
            raise ValueError('Post CSV must have username and body columns')
        for i, row in enumerate(reader, 1):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'Malformed post record {i}')
            username, body = row['username'], row['body']
            if username not in buckets:
                raise ValueError(f'Unknown post author: {username!r}')
            if not body.strip():
                raise ValueError('Use the preprocessed corpus: found an empty post')
            buckets[username].append(body)
            counts[username] += 1
            words[username] += len(body.split())
            if progress and i % 500000 == 0:
                print(f'Loaded {i:,} posts', flush=True)
    documents, stats = [], []
    for username in usernames:
        text = '\n'.join(buckets.pop(username))
        documents.append(text)
        stats.append({'post_count': counts[username], 'word_count': words[username],
                      'char_count': len(text)})
    return documents, stats


def make_vectorizer(kind, max_features=200000, min_df=3):
    common = dict(max_features=max_features, min_df=min_df, max_df=1.0,
                  sublinear_tf=True, use_idf=True, smooth_idf=True,
                  norm='l2', dtype=np.float32)
    if kind == 'words':
        return TfidfVectorizer(analyzer='word', ngram_range=(1, 2),
                               lowercase=True, token_pattern=WORD_PATTERN,
                               stop_words=None, **common)
    if kind == 'chars':
        return TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                               lowercase=False, **common)
    raise ValueError(f'Unknown TF-IDF view: {kind}')


def progress_documents(documents, label):
    for i, text in enumerate(documents, 1):
        yield text
        if i % 128 == 0 or i == len(documents):
            print(f'{label}: {i:,}/{len(documents):,} authors', flush=True)


def fit_transform_split(train_documents, heldout_documents, kind,
                        max_features=200000, min_df=3, progress=False):
    """Fit vocabulary and IDF only on train; heldout is a name -> texts mapping.

    Call this again inside every validation fold. Slicing matrices fitted on all
    train authors is not a valid replacement for refitting the representation.
    """
    vectorizer = make_vectorizer(kind, max_features, min_df)
    texts = progress_documents(train_documents, f'{kind} fit') if progress else train_documents
    matrices = {'train': vectorizer.fit_transform(texts).tocsr()}
    for name, documents in heldout_documents.items():
        texts = progress_documents(documents, f'{kind} {name}') if progress else documents
        matrices[name] = vectorizer.transform(texts).tocsr()
    return vectorizer, matrices


def fingerprint(path):
    path = Path(path).resolve()
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest}


def assign_folds(n_authors, n_splits=5, seed=20261125):
    assignments = np.empty(n_authors, dtype=np.int32)
    for fold, (_, validation) in enumerate(
            KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n_authors))):
        assignments[validation] = fold
    return assignments


def build_features(posts_path, train_path, test_path, output_dir,
                   max_features=200000, min_df=3, fold=None,
                   n_splits=5, seed=20261125, progress=True):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f'Choose a new output directory: {output_dir}')
    if fold is not None and not 0 <= fold < n_splits:
        raise ValueError('fold must be between 0 and n_splits - 1')
    if max_features < 1 or min_df < 1:
        raise ValueError('max_features and min_df must be positive')
    started = time.monotonic()
    sources = [Path(posts_path), Path(train_path), Path(test_path)]
    source_info = [fingerprint(p) for p in sources]
    train = read_authors(train_path, 'train')
    test = read_authors(test_path, 'test')
    authors = train + test
    documents, stats = load_documents(posts_path, authors, progress)
    assignments = assign_folds(len(train), n_splits, seed)
    fit_indices = np.arange(len(train)) if fold is None else np.flatnonzero(assignments != fold)
    split_indices = {'train': fit_indices}
    if fold is not None:
        split_indices['validation'] = np.flatnonzero(assignments == fold)
    split_indices['test'] = np.arange(len(train), len(authors))
    train_documents = [documents[i] for i in fit_indices]
    heldout = {name: [documents[i] for i in indices]
               for name, indices in split_indices.items() if name != 'train'}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.tfidf-', dir=output_dir.parent))
    try:
        row_fields = ['row_index', 'username', 'source_split', 'source_author_row',
                      'post_count', 'word_count', 'char_count']
        split_info = {}
        for name, indices in split_indices.items():
            with (work / f'rows_{name}.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=row_fields)
                writer.writeheader()
                for position, i in enumerate(indices):
                    writer.writerow({'row_index': position, 'username': authors[i]['username'],
                                     'source_split': authors[i]['source_split'],
                                     'source_author_row': authors[i]['source_author_row'], **stats[i]})
            split_info[name] = {
                'authors': len(indices),
                'posts': sum(stats[i]['post_count'] for i in indices),
                'empty_authors': [authors[i]['username'] for i in indices if not documents[i]],
            }
            if name != 'test':
                targets = np.asarray([authors[i]['labels'] for i in indices], dtype=np.float32)
                mask = ~np.isnan(targets)
                np.save(work / f'targets_{name}.npy', targets)
                np.save(work / f'target_mask_{name}.npy', mask)
                split_info[name]['missing_labels'] = dict(zip(TRAITS, (~mask).sum(axis=0).tolist()))
        with (work / 'folds.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['source_author_row', 'username', 'fold'])
            writer.writerows((i, author['username'], int(assignments[i])) for i, author in enumerate(train))

        views = {}
        for kind in ('words', 'chars'):
            print(f'Fitting {kind}: {len(fit_indices)} training authors', flush=True)
            view_started = time.monotonic()
            vectorizer, matrices = fit_transform_split(
                train_documents, heldout, kind, max_features, min_df, progress)
            folder = work / kind
            folder.mkdir()
            joblib.dump(vectorizer, folder / 'vectorizer.joblib', compress=3)
            with (folder / 'vocabulary.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['feature_index', 'term', 'idf'])
                writer.writerows((i, term, float(vectorizer.idf_[i]))
                                 for i, term in enumerate(vectorizer.get_feature_names_out()))
            matrix_info = {}
            for name, matrix in matrices.items():
                if not sparse.isspmatrix_csr(matrix) or matrix.dtype != np.float32:
                    raise AssertionError('Expected float32 CSR matrices')
                if matrix.shape != (len(split_indices[name]), len(vectorizer.vocabulary_)):
                    raise AssertionError('Matrix and author index do not align')
                if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
                    raise AssertionError('Invalid TF-IDF values')
                norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
                if not np.all(np.isclose(norms, 0) | np.isclose(norms, 1, atol=1e-5)):
                    raise AssertionError('Rows must be zero or L2-normalized')
                sparse.save_npz(folder / f'X_{name}.npz', matrix)
                zero = np.diff(matrix.indptr) == 0
                matrix_info[name] = {
                    'shape': list(matrix.shape), 'nnz': int(matrix.nnz),
                    'zero_rows': int(zero.sum()),
                    'zero_vector_authors': [authors[i]['username'] for i, z
                                            in zip(split_indices[name], zero) if z],
                }
            params = {k: v for k, v in vectorizer.get_params().items() if k != 'dtype'}
            params['dtype'] = 'float32'
            views[kind] = {'parameters': params, 'matrices': matrix_info,
                           'seconds': round(time.monotonic() - view_started, 2)}
            print(f'{kind}: {len(vectorizer.vocabulary_):,} features; '
                  f'{views[kind]["seconds"]:.1f} seconds', flush=True)
            del vectorizer, matrices

        if [fingerprint(p) for p in sources] != source_info:
            raise RuntimeError('Input files changed while building features')
        manifest = {
            'sources': source_info, 'trait_order': TRAITS,
            'fit_scope': 'all_training_authors' if fold is None else 'training_authors_excluding_validation_fold',
            'validation_fold': fold, 'n_splits': n_splits, 'seed': seed,
            'splits': split_info, 'views': views,
            'versions': {p: version(p) for p in ('numpy', 'scipy', 'scikit-learn', 'joblib')},
            'elapsed_seconds': round(time.monotonic() - started, 2),
            'notes': [
                'One document per author; all input posts retained, without truncation.',
                'Vocabulary and IDF are fitted on train rows only, never on held-out texts.',
                'NaN labels remain NaN; false mask entries must be ignored in supervised loss.',
                'Final-mode matrices fitted on all train must not be sliced for cross-validation.',
                'Use --fold or fit_transform_split to refit inside every validation partition.',
                'No regressors are trained and no predictions or RMSE scores are produced.',
            ],
        }
        (work / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
        os.rename(work, output_dir)
        print(f'Output: {output_dir}', flush=True)
        return manifest
    finally:
        if work.exists():
            shutil.rmtree(work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--posts', type=Path, default=ROOT / 'data/processed/posts_clean.csv')
    parser.add_argument('--authors-train', type=Path, default=ROOT / 'data/authors_train.csv')
    parser.add_argument('--authors-test', type=Path, default=ROOT / 'data/authors_test.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/features/tfidf_full')
    parser.add_argument('--max-features', type=int, default=200000)
    parser.add_argument('--min-df', type=int, default=3)
    parser.add_argument('--fold', type=int, default=None)
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20261125)
    args = parser.parse_args()
    build_features(args.posts, args.authors_train, args.authors_test, args.output_dir,
                   args.max_features, args.min_df, args.fold, args.n_splits, args.seed)


if __name__ == '__main__':
    main()
