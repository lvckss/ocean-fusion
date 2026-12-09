"""Nested block budgets from cached frozen embeddings; no encoder inference."""

import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from features.roberta import aggregate_blocks, atomic_json, block_priority
from features.tfidf import fingerprint


def nested_block_masks(names, author_rows, block_numbers, budgets, seed):
    rows, numbers = np.asarray(author_rows), np.asarray(block_numbers)
    budgets = tuple(int(k) for k in budgets)
    if not budgets or any(k < 1 for k in budgets) or len(set(budgets)) != len(budgets):
        raise ValueError('Budgets must be distinct positive integers')
    if rows.shape != numbers.shape or rows.ndim != 1:
        raise ValueError('Expected aligned block rows and original candidate numbers')
    if np.any((rows < 0) | (rows >= len(names))) or np.any(numbers < 0):
        raise ValueError('Invalid author rows or candidate block numbers')
    masks = {k: np.zeros(len(rows), dtype=bool) for k in sorted(budgets)}
    ranks = np.zeros(len(rows), dtype=np.int32)
    priorities = [block_priority(seed, names[int(row)], int(number)) for row, number in zip(rows, numbers)]
    for row in range(len(names)):
        indices = np.flatnonzero(rows == row)
        if len(set(numbers[indices].tolist())) != len(indices):
            raise ValueError('Candidate block numbers must be unique within an author')
        selected = sorted(indices, key=lambda i: (priorities[i], int(numbers[i])))
        for rank, index in enumerate(selected, 1):
            ranks[index] = rank
        for budget in masks:
            masks[budget][selected[:budget]] = True
    return masks, ranks, priorities


def prepare_budget_features(source_dir, output_dir, budgets=(8, 16, 32, 64)):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    parent = json.loads((source_dir / 'manifest.json').read_text())
    if not parent.get('complete') or not parent.get('block_embeddings', {}).get('hashes'):
        raise ValueError('Complete individual block embeddings are required')
    budgets = tuple(sorted(int(k) for k in budgets))
    if not budgets or max(budgets) > parent['signature']['max_blocks']:
        raise ValueError('The requested budget exceeds the cached sample; extract more blocks first')
    for name, digest in parent['block_embeddings']['hashes'].items():
        if fingerprint(source_dir / name)['sha256'] != digest:
            raise ValueError(f'Individual block checksum mismatch: {name}')
    authors = []
    for split in ('train', 'test'):
        with (source_dir / f'rows_{split}.csv').open(newline='') as f:
            authors.extend(csv.DictReader(f))
    assert len(authors) == parent['authors']
    names = [a['username'] for a in authors]
    vectors = np.load(source_dir / 'E_blocks.npy', mmap_mode='r')
    rows = np.load(source_dir / 'author_rows.npy')
    numbers = np.load(source_dir / 'block_numbers.npy')
    lengths = np.load(source_dir / 'lengths.npy')
    assert vectors.shape == tuple(parent['block_embeddings']['shape'])
    assert len(vectors) == len(rows) == len(numbers) == len(lengths)
    masks, ranks, priorities = nested_block_masks(names, rows, numbers, budgets, parent['signature']['seed'])
    available = np.bincount(rows, minlength=len(authors))
    signature = {'parent': fingerprint(source_dir / 'manifest.json'), 'budgets': list(budgets),
                 'sampling': 'top K original hash priorities per author; ties by candidate block number',
                 'selection_seed': parent['signature']['seed'], 'version': 1}
    if output_dir.exists():
        manifest = json.loads((output_dir / 'manifest.json').read_text())
        if manifest['signature'] != signature:
            raise ValueError('Budget features differ from requested inputs; choose another directory')
        for path, digest in manifest['output_hashes'].items():
            if fingerprint(output_dir / path)['sha256'] != digest:
                raise ValueError(f'Budget feature checksum mismatch: {path}')
        return manifest
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.block-budgets-', dir=output_dir.parent))
    coverage, relative_files = [], []
    try:
        with (work / 'block_selection.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['source_block_index', 'username', 'author_row', 'candidate_block_number',
                             'priority_hex', 'rank_within_cached_sample', *[f'keep_{k}' for k in budgets]])
            for i, row in enumerate(rows):
                writer.writerow([i, names[int(row)], int(row), int(numbers[i]), f'{priorities[i]:032x}',
                                 int(ranks[i]), *[bool(masks[k][i]) for k in budgets]])
        relative_files.append('block_selection.csv')
        for budget in budgets:
            mask = masks[budget]
            selected = np.bincount(rows[mask], minlength=len(authors))
            np.testing.assert_array_equal(selected, np.minimum(available, budget))
            E = aggregate_blocks(vectors, rows, len(authors), mask)
            directory = work / f'k_{budget:02d}'
            directory.mkdir()
            np.save(directory / 'selection_mask.npy', mask)
            split_data = [('train', slice(0, parent['n_train'])), ('test', slice(parent['n_train'], None))]
            for split, part in split_data:
                np.save(directory / f'E_{split}.npy', E[part])
                if budget == parent['signature']['max_blocks']:
                    np.testing.assert_array_equal(E[part], np.load(source_dir / f'E_{split}.npy'))
                split_authors = [dict(a, selected_blocks=str(n)) for a, n in zip(authors[part], selected[part])]
                with (directory / f'rows_{split}.csv').open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(split_authors[0]))
                    writer.writeheader(); writer.writerows(split_authors)
                subset = np.arange(len(authors))[part]
                coverage.append({'max_blocks': budget, 'split': split, 'n_autores': len(subset),
                                 'sin_bloques': int((selected[part] == 0).sum()),
                                 'autores_con_K_bloques': int((selected[part] == budget).sum()),
                                 'bloques_seleccionados': int(selected[part].sum()),
                                 'media_bloques_por_autor': float(selected[part].mean()),
                                 'tokens_con_especiales_sin_padding': int(lengths[mask & np.isin(rows, subset)].sum())})
            child = {'signature': {**parent['signature'], 'max_blocks': budget,
                                    'parent_block_vectors': signature['parent'],
                                    'budget_selection': signature['sampling'],
                                    'selection_mask_sha256': fingerprint(directory / 'selection_mask.npy')['sha256']},
                     'complete': True, 'n_train': parent['n_train'], 'n_test': parent['n_test'],
                     'authors': len(authors), 'blocks': int(mask.sum()), 'hidden_size': E.shape[1],
                     'empty_authors': [a['username'] for a, count in zip(authors, selected) if not count],
                     'encoder_inference_performed': False,
                     'output_hashes': {split: fingerprint(directory / f'E_{split}.npy')['sha256']
                                       for split in ('train', 'test')}}
            atomic_json(directory / 'manifest.json', child)
            relative_files.extend(str(p.relative_to(work)) for p in directory.iterdir() if p.is_file())
        manifest = {'signature': signature, 'coverage': coverage,
                    'authors_available_blocks': available.tolist(), 'nested_masks_verified': True,
                    'output_hashes': {path: fingerprint(work / path)['sha256'] for path in relative_files}}
        atomic_json(work / 'manifest.json', manifest)
        os.rename(work, output_dir)
    finally:
        if work.exists():
            shutil.rmtree(work)
    return manifest
