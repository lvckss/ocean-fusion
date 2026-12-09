"""Predict the current ensemble from v3 caches without retraining or legacy imports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from bigfive.pipeline import load, predict_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare with saved test predictions')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    results = root / 'experiments/results/v3/late_fusion_tfidf_estilo'
    features = root / 'data/features_v3'
    model = load(results / 'modelo.joblib')
    views = {k: sparse.load_npz(features / 'tfidf_full' / k / 'X_test.npz') for k in ('words', 'chars')}
    manual = np.load(features / 'estilo/X_original_test.npy')
    empty = pd.read_csv(features / 'estilo/rows_test.csv').clean_posts.to_numpy() == 0
    predictions = predict_features(model, views, manual, empty)
    if args.check:
        np.testing.assert_allclose(predictions, np.load(results / 'pred_test.npy'), rtol=0, atol=1e-7)
        print(f'Predicciones reproducidas: {predictions.shape[0]} autores, cinco rasgos.')
    else:
        print(pd.DataFrame(predictions).to_string(index=False, header=False))


if __name__ == '__main__':
    main()
