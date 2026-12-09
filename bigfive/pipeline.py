"""Fit reusable components and predict with the saved TF-IDF/CatBoost ensemble.

Inputs are lists of cleaned posts per author, in the desired output order.
Experiments own nested validation, hyperparameter selection and OOF calibration.
"""

import joblib
import numpy as np
from scipy import sparse

from bigfive.features import GROUPS, COLUMNS, manual_features, make_vectorizer, combine_feature_blocks
from bigfive.models import fit_final_ridge, predict_ridge, fit_catboost, predict_catboost, fuse_predictions


def fit_tfidf(posts_by_author, y, alphas, *, min_df=3, max_features=200000):
    """Fit on training authors only, with five internally selected alphas."""
    documents = ['\n'.join(posts) for posts in posts_by_author]
    vectorizers, matrices = {}, []
    for kind in ('words', 'chars'):
        vectorizers[kind] = make_vectorizer(kind, min_df=min_df, max_features=max_features)
        matrices.append(vectorizers[kind].fit_transform(documents).tocsr())
    X = combine_feature_blocks(matrices, [.5, .5])
    model, _ = fit_final_ridge(X, sparse.csr_matrix((0, X.shape[1])), y, alphas)
    model.update(kind='tfidf_words_chars_ridge', vectorizers=vectorizers,
                 view_order=['words', 'chars'], view_weights={'words': .5, 'chars': .5})
    return model


def fit_manual(posts_by_author, y, configs, *, group='all85'):
    """Original feature semantics; configurations are selected by the experiment."""
    model = fit_catboost(manual_features(posts_by_author, group), y, configs)
    model['spec'] = {'group': group, 'algorithm': 'catboost'}
    return model


def ensemble(tfidf_model, manual_model, weights):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (5,) or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
        raise ValueError('Provide five fusion weights calibrated on training OOF predictions')
    return {'kind': 'fusion_v3', 'tfidf_model': tfidf_model,
            'estilo_model': manual_model, 'weights_estilo': weights}


def load(path):
    """Load a trusted local project artifact, including the current v3 ensemble."""
    return joblib.load(path)


def predict_features(model, views, manual, empty):
    """Predict from aligned cached matrices; useful for regression checks."""
    if model.get('kind') == 'fusion_v3':
        return fuse_predictions(predict_features(model['tfidf_model'], views, manual, empty),
                                predict_features(model['estilo_model'], views, manual, empty),
                                model['weights_estilo'])
    if 'spec' in model:
        spec = model['spec']
        if spec['algorithm'] != 'catboost' or spec.get('variant', 'original') != 'original':
            raise ValueError('This pipeline supports the original-feature CatBoost branch')
        ids = [COLUMNS.index(name) for name in GROUPS[spec['group']]]
        return predict_catboost(model, np.asarray(manual)[:, ids], empty)
    X = combine_feature_blocks([views[k] for k in model['view_order']],
                               [model['view_weights'][k] for k in model['view_order']])
    return predict_ridge(model, X)


def predict(model, posts_by_author):
    """Predict five traits per author; [] gets the relevant training prior."""
    posts_by_author = [list(posts) for posts in posts_by_author]
    if not posts_by_author:
        return np.empty((0, 5), dtype=np.float64)
    empty = np.asarray([not posts for posts in posts_by_author])
    manual = manual_features(posts_by_author)
    lexical = model.get('tfidf_model', model)
    views = {}
    if 'vectorizers' in lexical:
        documents = ['\n'.join(posts) for posts in posts_by_author]
        views = {k: lexical['vectorizers'][k].transform(documents).tocsr()
                 for k in lexical['view_order']}
    return predict_features(model, views, manual, empty)
