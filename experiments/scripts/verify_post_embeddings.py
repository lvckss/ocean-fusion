"""Verify all four complete caches, optionally waiting for the active CUDA job."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from bigfive.post_embeddings import DEFAULT_OUTPUT, SPECS, atomic_json, fingerprint


def verify(output):
    output = Path(output)
    inputs = json.loads((output / 'inputs/manifest.json').read_text())
    n = inputs['posts']
    for source in inputs['signature']['sources']:
        assert fingerprint(source['path'])['sha256'] == source['sha256'], source['path']
    for name, info in inputs['files'].items():
        assert fingerprint(output / 'inputs' / name)['sha256'] == info['sha256'], name
    index = np.load(output / 'inputs/post_index.npy', mmap_mode='r')
    assert index.shape == (n,)
    assert np.all(np.diff(index['source_post_id']) > 0)
    manifest_hash = fingerprint(output / 'inputs/manifest.json')['sha256']
    proof = {'complete': True, 'posts_per_model': n, 'authors': inputs['authors'],
             'by_split': inputs['by_split'], 'source_corpus_and_splits_unchanged': True,
             'inputs_manifest_sha256': manifest_hash, 'models': {}}
    for name, spec in SPECS.items():
        folder = output / name
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['complete'] and manifest['completed_posts'] == n, name
        assert manifest['signature']['model'] == spec
        assert manifest['signature']['inputs_manifest_sha256'] == manifest_hash
        assert fingerprint(Path(__file__).resolve().parents[2] / 'bigfive/post_embeddings.py')['sha256'] == manifest['signature']['inference_source_sha256']
        X = np.load(folder / 'embeddings.npy', mmap_mode='r')
        done = np.load(folder / 'done.npy', mmap_mode='r')
        lengths = np.load(folder / 'raw_token_lengths.npy', mmap_mode='r')
        assert X.shape == (n, spec['dimension']) and X.dtype == np.float16
        assert done.shape == lengths.shape == (n,) and done.all() and (lengths > 0).all()
        max_norm_error = 0.
        for start in range(0, n, 32768):
            block = X[start:start+32768].astype(np.float32)
            assert np.isfinite(block).all(), (name, start)
            error = float(np.abs(np.linalg.norm(block, axis=1)-1).max())
            assert error < .01, (name, start, error)
            max_norm_error = max(max_norm_error, error)
        proof['models'][name] = {'shape': list(X.shape), 'dtype': 'float16',
                                'completed_rows': n, 'all_vectors_finite_and_normalized': True,
                                'maximum_norm_error': max_norm_error,
                                'maximum_raw_tokens': int(lengths.max()),
                                'truncated_posts': int(np.count_nonzero(lengths > spec['max_length'])),
                                'embeddings_file': fingerprint(folder / 'embeddings.npy')}
        print(f'{name}: {n:,} filas FP16 verificadas', flush=True)
    atomic_json(output / 'verification.json', proof)
    print('Los cuatro modelos están completos y verificados.', flush=True)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    while True:
        complete = []
        for name in SPECS:
            path = args.output / name / 'manifest.json'
            complete.append(path.exists() and json.loads(path.read_text()).get('complete', False))
        if all(complete):
            break
        if not args.wait:
            parser.error('Not all four models have finished')
        pid = int((args.output / 'extraction.pid').read_text().strip())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            atomic_json(args.output / 'verification_failed.json', {
                'complete': False, 'reason': 'Extraction exited before all four models finished',
                'finished_models': [name for name, done in zip(SPECS, complete) if done]})
            raise RuntimeError('Extraction stopped; see extraction.log and rerun the extraction command') from None
        time.sleep(30)
    verify(args.output)


if __name__ == '__main__':
    main()
