"""Original 66 lexical + 19 writing features and word/character TF-IDF."""

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from bigfive import _estilo

COLUMNS = list(_estilo.features('', 0))
LEXICAL = [f'a_{key}' for key in _estilo.LEX1] + [f'b_{key}' for key in _estilo.LEX2]
WRITING = [key for key in COLUMNS if key not in LEXICAL]
GROUPS = {'writing19': WRITING, 'lexical66': LEXICAL, 'all85': COLUMNS}
GROUPS['all76_no_mbti'] = [c for c in COLUMNS if c != 'a_mbti' and not c.startswith('b_mb_')]
GROUPS['lexical57_no_mbti'] = [c for c in LEXICAL if c != 'a_mbti' and not c.startswith('b_mb_')]


def manual_features(posts_by_author, group='all85'):
    """Clean posts in author order; keep the original separator, cap and counts."""
    columns = GROUPS[group]
    rows = []
    for posts in posts_by_author:
        posts = list(posts)
        if any(not isinstance(p, str) or not p.strip() for p in posts):
            raise ValueError('Provide nonempty cleaned posts; use [] for empty authors')
        if not posts:
            rows.append(np.zeros(len(columns)))
            continue
        values = _estilo.features(' \n '.join(posts), len(posts))
        rows.append([values[key] for key in columns])
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(columns))


WORD_PATTERN = r"(?u)\b\w+(?:['’]\w+)*\b"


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

def progress_documents(documents, label):
    for i, text in enumerate(documents, 1):
        yield text
        if i % 128 == 0 or i == len(documents):
            print(f'{label}: {i:,}/{len(documents):,} authors', flush=True)

def combine_feature_blocks(matrices, weights):
    """Fixed weighted concatenation; no second normalization after joining."""
    weights = np.asarray(weights, dtype=np.float64)
    if len(matrices) != len(weights) or not len(weights):
        raise ValueError('Each feature block needs a positive weight')
    if np.any(weights <= 0) or not np.isclose(weights.sum(), 1):
        raise ValueError('Positive block weights must sum to one')
    if len({matrix.shape[0] for matrix in matrices}) != 1:
        raise ValueError('Feature blocks must contain the same author rows')
    return sparse.hstack([matrix.astype(np.float64, copy=False) * np.sqrt(weight)
                          for matrix, weight in zip(matrices, weights)], format='csr')
