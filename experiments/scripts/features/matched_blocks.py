"""Text and frozen embeddings derived from exactly the same selected blocks."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from features.roberta import ROOT, aggregate_blocks, atomic_json, load_tokenizer
from features.tfidf import fingerprint


def byte_vocabulary(tokenizer):
    # Inverse of the reversible GPT-2/RoBERTa byte alphabet. Unlike decoding
    # with replacement characters, this lets us require valid UTF-8 exactly.
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codepoints = values.copy()
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            codepoints.append(256 + extra)
            extra += 1
    inverse = {chr(code): value for value, code in zip(values, codepoints)}
    specials = set(tokenizer.all_special_ids)
    return {index: bytes(inverse[c] for c in token)
            for token, index in tokenizer.get_vocab().items() if index not in specials}


def strict_block_text(ids, vocabulary):
    segments, current = [], bytearray()
    for token in ids:
        if int(token) in vocabulary:
            current.extend(vocabulary[int(token)])
        else:
            segments.append(current.decode('utf-8', errors='strict'))
            current.clear()
    segments.append(current.decode('utf-8', errors='strict'))
    # Special-token boundaries are whitespace boundaries in the lexical view;
    # their spelling and IDs are never features. No content bytes are replaced.
    return '\n'.join(segments).strip('\n')


def prepare_text(blocks_dir, model_dir, output_dir):
    blocks_dir, model_dir, output_dir = map(Path, (blocks_dir, model_dir, output_dir))
    files = ('manifest.json', 'input_ids.npy', 'lengths.npy', 'author_rows.npy',
             'block_numbers.npy', 'authors.csv')
    signature = {'blocks': {name: fingerprint(blocks_dir / name) for name in files},
                 'model': fingerprint(model_dir / 'manifest.json'),
                 'rule': 'same valid-UTF8 nonblank blocks for both representations', 'version': 1}
    if output_dir.exists():
        manifest = json.loads((output_dir / 'manifest.json').read_text())
        if manifest['signature'] != signature:
            raise ValueError('Matched-text cache uses different source blocks')
        for name, digest in manifest['output_hashes'].items():
            assert fingerprint(output_dir / name)['sha256'] == digest
        return manifest
    tokenizer = load_tokenizer(model_dir)
    vocabulary = byte_vocabulary(tokenizer)
    ids = np.load(blocks_dir / 'input_ids.npy', mmap_mode='r')
    lengths = np.load(blocks_dir / 'lengths.npy')
    rows = np.load(blocks_dir / 'author_rows.npy')
    numbers = np.load(blocks_dir / 'block_numbers.npy')
    with (blocks_dir / 'authors.csv').open(newline='') as f:
        authors = list(csv.DictReader(f))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.matched-blocks-', dir=output_dir.parent))
    keep = np.zeros(len(rows), dtype=bool)
    excluded = Counter()
    try:
        with (work / 'posts_blocks.csv').open('w', newline='') as texts, (work / 'blocks.csv').open('w', newline='') as audit:
            writer = csv.writer(texts)
            writer.writerow(['source_block_index', 'username', 'body'])
            log = csv.writer(audit)
            log.writerow(['source_block_index', 'username', 'author_row', 'candidate_block_number',
                          'length', 'kept', 'exclusion_reason'])
            for i, (row, length) in enumerate(zip(rows, lengths)):
                reason, text = '', ''
                try:
                    text = strict_block_text(ids[i, :int(length)], vocabulary)
                    if not text.strip():
                        reason = 'blank_text'
                except UnicodeDecodeError:
                    reason = 'invalid_utf8_fragment'
                name = authors[int(row)]['username']
                keep[i] = not reason
                if keep[i]:
                    writer.writerow([i, name, text])
                else:
                    excluded[reason] += 1
                log.writerow([i, name, int(row), int(numbers[i]), int(length), bool(keep[i]), reason])
        np.save(work / 'keep_mask.npy', keep)
        counts = np.bincount(rows[keep], minlength=len(authors))
        manifest = {'signature': signature, 'original_blocks': len(rows),
                    'kept_blocks': int(keep.sum()), 'excluded_by_reason': dict(excluded),
                    'authors': len(authors), 'authors_without_blocks': [
                        a['username'] for a, count in zip(authors, counts) if not count],
                    'separators': 'special tokens become newline boundaries; no content bytes replaced',
                    'output_hashes': {name: fingerprint(work / name)['sha256'] for name in
                                      ('posts_blocks.csv', 'blocks.csv', 'keep_mask.npy')}}
        atomic_json(work / 'manifest.json', manifest)
        os.rename(work, output_dir)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(json.dumps({k: manifest[k] for k in ('original_blocks', 'kept_blocks', 'excluded_by_reason')}, indent=2), flush=True)
    return manifest


def prepare_embeddings(block_embeddings_dir, matched_dir, output_dir):
    source, matched, output = map(Path, (block_embeddings_dir, matched_dir, output_dir))
    parent = json.loads((source / 'manifest.json').read_text())
    if not parent.get('complete') or 'block_embeddings' not in parent:
        raise ValueError('Complete individual block embeddings are required')
    text_manifest = json.loads((matched / 'manifest.json').read_text())
    expected_blocks = text_manifest['signature']['blocks']['manifest.json']['sha256']
    assert parent['signature']['block_manifest_sha256'] == expected_blocks
    for name, digest in parent['block_embeddings']['hashes'].items():
        assert fingerprint(source / name)['sha256'] == digest
    keep = np.load(matched / 'keep_mask.npy')
    assert fingerprint(matched / 'keep_mask.npy')['sha256'] == text_manifest['output_hashes']['keep_mask.npy']
    vectors = np.load(source / 'E_blocks.npy', mmap_mode='r')
    rows = np.load(source / 'author_rows.npy')
    E = aggregate_blocks(vectors, rows, parent['authors'], keep)
    inputs = [matched / 'posts_blocks.csv', ROOT / 'data/authors_train.csv', ROOT / 'data/authors_test.csv']
    signature = {**parent['signature'], 'data_sources': [fingerprint(p) for p in inputs],
                 'parent_embeddings': fingerprint(source / 'manifest.json'),
                 'shared_text_manifest': fingerprint(matched / 'manifest.json')}
    if output.exists():
        manifest = json.loads((output / 'manifest.json').read_text())
        if manifest['signature'] != signature:
            raise ValueError('Matched embeddings have different sources')
        return manifest
    output.mkdir(parents=True)
    n_train = parent['n_train']
    counts = np.bincount(rows[keep], minlength=parent['authors'])
    for split, values, start, end in (('train', E[:n_train], 0, n_train),
                                     ('test', E[n_train:], n_train, len(E))):
        np.save(output / f'E_{split}.npy', values)
        with (source / f'rows_{split}.csv').open(newline='') as f:
            authors = list(csv.DictReader(f))
        for row, count in zip(authors, counts[start:end]):
            row['selected_blocks'] = str(count)
        with (output / f'rows_{split}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(authors[0]))
            writer.writeheader(); writer.writerows(authors)
    manifest = {**parent, 'signature': signature, 'blocks': int(keep.sum()),
                'empty_authors': text_manifest['authors_without_blocks'],
                'block_embeddings': {'parent': str(source), 'keep_mask': fingerprint(matched / 'keep_mask.npy')},
                'output_hashes': {split: fingerprint(output / f'E_{split}.npy')['sha256'] for split in ('train', 'test')}}
    atomic_json(output / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blocks-dir', type=Path, default=ROOT / 'data/features_v2/roberta_blocks_64x512')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'data/models/roberta-base')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/features_v2/matched_64x512')
    parser.add_argument('--embeddings-dir', type=Path, help='Also aggregate stored block vectors using the shared mask')
    args = parser.parse_args()
    prepare_text(args.blocks_dir, args.model_dir, args.output_dir)
    if args.embeddings_dir is not None:
        prepare_embeddings(args.embeddings_dir, args.output_dir, args.output_dir / 'roberta_frozen')


if __name__ == '__main__':
    main()
