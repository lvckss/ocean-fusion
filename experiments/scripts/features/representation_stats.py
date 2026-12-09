"""Frozen per-author mean and population-standard-deviation representations."""

import csv
import json
from pathlib import Path

import numpy as np

from features.roberta import atomic_json
from features.tfidf import fingerprint


def mean_std_features(vectors, rows, n_authors):
    vectors, rows = np.asarray(vectors), np.asarray(rows)
    if vectors.ndim != 2 or rows.shape != (len(vectors),) or not np.isfinite(vectors).all():
        raise ValueError('Expected aligned finite instance vectors and author rows')
    if np.any((rows < 0) | (rows >= n_authors)):
        raise ValueError('Invalid author rows')
    means = np.zeros((n_authors, vectors.shape[1]), dtype=np.float64)
    stds = np.zeros_like(means)
    for row in range(n_authors):
        values = vectors[rows == row].astype(np.float64)
        if len(values):
            means[row] = values.mean(axis=0)
            stds[row] = values.std(axis=0, ddof=0)
    joined = np.concatenate([means, stds], axis=1)
    norms = np.linalg.norm(joined, axis=1, keepdims=True)
    normalized = (joined / np.where(norms > 0, norms, 1)).astype(np.float32)
    return normalized, means, stds


def prepare_mean_std(source_dir, output_dir):
    source, output = Path(source_dir), Path(output_dir)
    parent = json.loads((source / 'manifest.json').read_text())
    if not parent.get('complete') or 'hashes' not in parent.get('block_embeddings', {}):
        raise ValueError('Complete individual block vectors are required')
    for name, digest in parent['block_embeddings']['hashes'].items():
        assert fingerprint(source / name)['sha256'] == digest
    signature = {**parent['signature'], 'parent_vectors': fingerprint(source / 'manifest.json'),
                 'pooling_author': 'concatenate raw mean and population std(ddof=0), then joint author L2',
                 'statistics_version': 1}
    if output.exists():
        manifest = json.loads((output / 'manifest.json').read_text())
        if manifest['signature'] != signature:
            raise ValueError('Mean/std cache differs; choose another output directory')
        return manifest
    vectors = np.load(source / 'E_blocks.npy', mmap_mode='r')
    rows = np.load(source / 'author_rows.npy')
    E, means, stds = mean_std_features(vectors, rows, parent['authors'])
    output.mkdir(parents=True)
    np.save(output / 'raw_means.npy', means)
    np.save(output / 'raw_population_std.npy', stds)
    for split, part in (('train', slice(0, parent['n_train'])), ('test', slice(parent['n_train'], None))):
        np.save(output / f'E_{split}.npy', E[part])
        with (source / f'rows_{split}.csv').open(newline='') as f:
            authors = list(csv.DictReader(f))
        with (output / f'rows_{split}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(authors[0]))
            writer.writeheader(); writer.writerows(authors)
    manifest = {'signature': signature, 'complete': True, 'n_train': parent['n_train'],
                'n_test': parent['n_test'], 'authors': parent['authors'], 'hidden_size': E.shape[1],
                'blocks': len(vectors), 'empty_authors': parent['empty_authors'],
                'encoder_inference_performed': False, 'std_ddof': 0,
                'single_instance_std': 'zero', 'normalization': 'joint L2 after concatenation',
                'output_hashes': {s: fingerprint(output / f'E_{s}.npy')['sha256'] for s in ('train', 'test')}}
    atomic_json(output / 'manifest.json', manifest)
    return manifest
