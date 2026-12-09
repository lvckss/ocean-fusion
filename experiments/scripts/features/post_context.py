"""Matched complete-post content encoded separately or in arbitrary windows."""

import argparse
import csv
import hashlib
import heapq
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from features.roberta import (ROOT, aggregate_blocks, atomic_json, block_priority,
                              load_encoder, load_tokenizer, prepare_model)
from features.tfidf import fingerprint, read_authors


DEFAULT_ROOT = ROOT / 'data/features_v2/post_context_control'


def prepare_selection(output_dir=DEFAULT_ROOT / 'selection', max_posts=64, seed=20261125):
    output = Path(output_dir)
    paths = [ROOT / 'data/processed_v2/posts_clean.csv', ROOT / 'data/authors_train.csv', ROOT / 'data/authors_test.csv']
    model_dir = ROOT / 'data/models/roberta-base'
    model_manifest = prepare_model(model_dir, offline=True)
    signature = {'sources': [fingerprint(p) for p in paths], 'max_posts': max_posts, 'seed': seed,
                 'sampling': 'top hash priorities of seed, username and original source_post_id',
                 'model': model_manifest, 'truncation': False, 'version': 1}
    if output.exists():
        existing = json.loads((output / 'manifest.json').read_text())
        if existing['signature'] != signature:
            raise ValueError('Selected posts have different sources or sampling settings')
        return existing
    train, test = read_authors(paths[1], 'train'), read_authors(paths[2], 'test')
    authors = train + test
    heaps = {a['username']: [] for a in authors}
    csv.field_size_limit(10**8)
    with paths[0].open(newline='', encoding='utf-8-sig') as f:
        for number, row in enumerate(csv.DictReader(f), 1):
            source_id = int(row['source_post_id'])
            priority = block_priority(seed, row['username'], source_id)
            entry = (-priority, -source_id, row['body'])
            heap = heaps[row['username']]
            if len(heap) < max_posts:
                heapq.heappush(heap, entry)
            elif entry[:2] > heap[0][:2]:
                heapq.heapreplace(heap, entry)
            if number % 500000 == 0:
                print(f'Selección de posts: {number:,} revisados', flush=True)
    selected = [(r, -entry[1], entry[2]) for r, author in enumerate(authors)
                for entry in sorted(heaps[author['username']], key=lambda e: -e[1])]
    tokenizer = load_tokenizer(model_dir)
    special = set(tokenizer.all_special_ids)
    tokens, offsets, content_counts = [], [0], []
    for start in range(0, len(selected), 512):
        texts = [row[2] for row in selected[start:start+512]]
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False,
                            return_attention_mask=False, return_token_type_ids=False)['input_ids']
        for values in encoded:
            tokens.extend(values)
            offsets.append(len(tokens))
            content_counts.append(sum(v not in special for v in values))
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.selected-posts-', dir=output.parent))
    try:
        np.save(work / 'tokens.npy', np.asarray(tokens, dtype=np.int32))
        np.save(work / 'offsets.npy', np.asarray(offsets, dtype=np.int64))
        np.save(work / 'post_author_rows.npy', np.asarray([r[0] for r in selected], dtype=np.int32))
        np.save(work / 'source_post_ids.npy', np.asarray([r[1] for r in selected], dtype=np.int64))
        np.save(work / 'content_counts.npy', np.asarray(content_counts, dtype=np.int32))
        with (work / 'selected_posts.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['post_index', 'author_row', 'username', 'source_post_id', 'tokens', 'content_tokens', 'body'])
            for i, (row, source_id, body) in enumerate(selected):
                writer.writerow([i, row, authors[row]['username'], source_id,
                                 offsets[i+1]-offsets[i], content_counts[i], body])
        with (work / 'authors.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['author_row', 'username', 'split'])
            writer.writerows((i, a['username'], a['source_split']) for i, a in enumerate(authors))
        manifest = {'signature': signature, 'n_train': len(train), 'n_test': len(test),
                    'authors': len(authors), 'selected_posts': len(selected),
                    'content_tokens': int(sum(content_counts)),
                    'special_ids': tokenizer.all_special_ids, 'bos': tokenizer.bos_token_id,
                    'eos': tokenizer.eos_token_id, 'pad': tokenizer.pad_token_id,
                    'output_hashes': {p.name: fingerprint(p)['sha256'] for p in work.iterdir()}}
        atomic_json(work / 'manifest.json', manifest)
        os.rename(work, output)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(f'Posts seleccionados: {len(selected):,}; tokens de contenido: {sum(content_counts):,}', flush=True)
    return manifest


def assemble_units(post_tokens, author_rows, n_authors, mode, bos, eos, special_ids, max_tokens=512):
    """Return context windows plus exact per-post spans; retain long-post tails."""
    if mode not in ('independent', 'packed'):
        raise ValueError('Use independent or packed contexts')
    special = set(special_ids)
    units, unit_rows, segments, counts = [], [], [], []
    capacity = max_tokens - 2

    def emit(values, owners, author):
        count = sum(int(t) not in special for t in values)
        if not count:
            return
        unit = len(units)
        units.append(np.asarray([bos, *values, eos], dtype=np.int32))
        unit_rows.append(author); counts.append(count)
        begin = 0
        while begin < len(values):
            owner = owners[begin]
            end = begin + 1
            while end < len(values) and owners[end] == owner:
                end += 1
            n = sum(int(t) not in special for t in values[begin:end])
            if owner >= 0 and n:
                segments.append((unit, owner, begin+1, end+1, n))
            begin = end

    if mode == 'independent':
        for post, values in enumerate(post_tokens):
            for start in range(0, len(values), capacity):
                chunk = values[start:start+capacity].tolist()
                emit(chunk, [post] * len(chunk), int(author_rows[post]))
    else:
        for author in range(n_authors):
            buffer, owners = [], []
            for post in np.flatnonzero(np.asarray(author_rows) == author):
                values = [*post_tokens[post].tolist(), eos]
                assigned = [int(post)] * (len(values)-1) + [-1]
                position = 0
                while position < len(values):
                    take = min(capacity-len(buffer), len(values)-position)
                    buffer.extend(values[position:position+take]); owners.extend(assigned[position:position+take])
                    position += take
                    if len(buffer) == capacity:
                        emit(buffer, owners, author); buffer, owners = [], []
            if buffer:
                emit(buffer, owners, author)
    return units, np.asarray(unit_rows, dtype=np.int32), np.asarray(segments, dtype=np.int32).reshape(-1, 5), np.asarray(counts, dtype=np.int32)


def prepare_units(selection_dir, output_dir, mode):
    selection, output = Path(selection_dir), Path(output_dir)
    parent = json.loads((selection / 'manifest.json').read_text())
    signature = {'selection': fingerprint(selection / 'manifest.json'), 'mode': mode, 'max_tokens': 512,
                 'packing': 'independent complete posts split at 510, or continuous EOS-separated author stream', 'version': 1}
    if output.exists():
        existing = json.loads((output / 'manifest.json').read_text())
        if existing['signature'] != signature:
            raise ValueError('Context units use different inputs')
        return existing
    tokens = np.load(selection / 'tokens.npy')
    offsets = np.load(selection / 'offsets.npy')
    posts = [tokens[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    rows = np.load(selection / 'post_author_rows.npy')
    units, unit_rows, segments, counts = assemble_units(posts, rows, parent['authors'], mode,
                                                       parent['bos'], parent['eos'], parent['special_ids'])
    np.testing.assert_array_equal(np.bincount(segments[:, 1], weights=segments[:, 4], minlength=len(posts)),
                                  np.load(selection / 'content_counts.npy'))
    # Verify not just token counts but token identity and order for every post.
    special = set(parent['special_ids'])
    digests = [hashlib.sha256() for _ in posts]
    for unit, post, begin, end, _ in segments:
        values = np.asarray([t for t in units[unit][begin:end] if int(t) not in special], dtype=np.int32)
        digests[post].update(values.tobytes())
    for values, digest in zip(posts, digests):
        expected = np.asarray([t for t in values if int(t) not in special], dtype=np.int32)
        assert digest.hexdigest() == hashlib.sha256(expected.tobytes()).hexdigest()
    content_digest = hashlib.sha256(''.join(d.hexdigest() for d in digests).encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.post-units-', dir=output.parent))
    try:
        ids = np.lib.format.open_memmap(work / 'input_ids.npy', mode='w+', dtype=np.int32, shape=(len(units), 512))
        ids[:] = parent['pad']
        lengths = []
        for i, values in enumerate(units):
            ids[i, :len(values)] = values; lengths.append(len(values))
        ids.flush(); del ids
        for name, value in (('lengths', np.asarray(lengths, dtype=np.int16)), ('author_rows', unit_rows),
                            ('segments', segments), ('content_counts', counts)):
            np.save(work / f'{name}.npy', value)
        manifest = {'signature': signature, 'units': len(units), 'segments': len(segments),
                    'posts': len(posts), 'content_tokens': int(counts.sum()), 'content_identity_sha256': content_digest,
                    'output_hashes': {p.name: fingerprint(p)['sha256'] for p in work.iterdir()}}
        atomic_json(work / 'manifest.json', manifest)
        os.rename(work, output)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(f'{mode}: {len(units):,} contextos; contenido idéntico verificado', flush=True)
    return manifest


def extract_contexts(selection_dir, units_dir, output_dir, model, device, model_manifest, batch_size=64):
    import torch
    from importlib.metadata import version
    selection, units_dir, output = map(Path, (selection_dir, units_dir, output_dir))
    parent = json.loads((selection / 'manifest.json').read_text())
    units_manifest = json.loads((units_dir / 'manifest.json').read_text())
    for name, digest in units_manifest['output_hashes'].items():
        assert fingerprint(units_dir / name)['sha256'] == digest
    signature = {'selection': fingerprint(selection / 'manifest.json'), 'units': fingerprint(units_dir / 'manifest.json'),
                 'model': model_manifest, 'device': device, 'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
                 'dtype': str(next(model.parameters()).dtype), 'batch_size': batch_size,
                 'batching': 'fixed stable length-sorted batches; incomplete batches recomputed on resume',
                 'token_pooling': 'float64 sums of last-hidden non-special tokens',
                 'versions': {p: version(p) for p in ('torch', 'transformers', 'numpy')}, 'version': 1}
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing['signature'] != signature:
            raise ValueError('Context embeddings use a different numerical setup')
        if existing.get('complete'):
            return existing
    atomic_json(manifest_path, {'signature': signature, 'complete': False})
    ids = np.load(units_dir / 'input_ids.npy', mmap_mode='r')
    lengths = np.load(units_dir / 'lengths.npy')
    segments = np.load(units_dir / 'segments.npy')
    counts = np.load(units_dir / 'content_counts.npy')
    offsets = np.r_[0, np.cumsum(np.bincount(segments[:, 0], minlength=len(ids)))]
    np.testing.assert_array_equal(segments[:, 0], np.repeat(np.arange(len(ids)), np.diff(offsets)))
    def memory(name, shape, dtype, initial):
        path = output / name
        if path.exists():
            return np.lib.format.open_memmap(path, mode='r+')
        values = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)
        values[:] = initial; values.flush()
        return values
    E = memory('E_units.npy', (len(ids), model.config.hidden_size), np.float32, np.nan)
    sums = memory('segment_sums.npy', (len(segments), model.config.hidden_size), np.float64, np.nan)
    done = memory('done.npy', (len(ids),), bool, False)
    order = np.argsort(lengths, kind='stable')
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            chosen = order[start:start+batch_size]
            if done[chosen].all():
                continue
            width = int(lengths[chosen].max())
            batch = torch.tensor(np.asarray(ids[chosen, :width]).copy(), dtype=torch.long, device=device)
            valid = torch.arange(width, device=device)[None] < torch.as_tensor(lengths[chosen], device=device)[:, None]
            content = valid.clone()
            for token in parent['special_ids']:
                content &= batch != token
            hidden = model(input_ids=batch, attention_mask=valid).last_hidden_state.float()
            prefix = torch.cat([torch.zeros((len(chosen), 1, hidden.shape[-1]), dtype=torch.float64, device=device),
                                (hidden.double() * content[:, :, None]).cumsum(dim=1)], dim=1)
            local = torch.arange(len(chosen), device=device)
            unit_sums = prefix[local, torch.as_tensor(lengths[chosen], dtype=torch.long, device=device)]
            np.testing.assert_array_equal(content.sum(1).cpu().numpy(), counts[chosen])
            E[chosen] = (unit_sums / torch.as_tensor(counts[chosen], device=device)[:, None]).float().cpu().numpy()
            segment_ids = np.concatenate([np.arange(offsets[u], offsets[u+1]) for u in chosen])
            local_rows = np.repeat(np.arange(len(chosen)), [offsets[u+1]-offsets[u] for u in chosen])
            local_rows = torch.as_tensor(local_rows, device=device)
            begin = torch.as_tensor(segments[segment_ids, 2], device=device)
            end = torch.as_tensor(segments[segment_ids, 3], device=device)
            sums[segment_ids] = (prefix[local_rows, end] - prefix[local_rows, begin]).cpu().numpy()
            E.flush(); sums.flush()
            done[chosen] = True; done.flush()
            if start % (batch_size*32) == 0 or start+batch_size >= len(order):
                print(f'{units_dir.name}: {int(done.sum()):,}/{len(ids):,} contextos', flush=True)
    assert done.all() and np.isfinite(E).all() and np.isfinite(sums).all()
    post_sums = np.zeros((parent['selected_posts'], model.config.hidden_size), dtype=np.float64)
    np.add.at(post_sums, segments[:, 1], sums)
    post_counts = np.load(selection / 'content_counts.npy')
    E_posts = (post_sums / np.maximum(post_counts, 1)[:, None]).astype(np.float32)
    np.save(output / 'E_posts.npy', E_posts)
    result = {'signature': signature, 'complete': True, 'units': len(ids), 'posts': len(E_posts),
              'hidden_size': model.config.hidden_size, 'seconds': time.monotonic()-started,
              'content_identity_sha256': units_manifest['content_identity_sha256'],
              'output_hashes': {name: fingerprint(output / name)['sha256'] for name in
                                ('E_units.npy', 'segment_sums.npy', 'E_posts.npy')}}
    atomic_json(manifest_path, result)
    return result


def prepare_author_features(selection_dir, embeddings_dir, units_dir, output_dir, pooling):
    selection, embeddings, units_dir, output = map(Path, (selection_dir, embeddings_dir, units_dir, output_dir))
    parent = json.loads((selection / 'manifest.json').read_text())
    encoded = json.loads((embeddings / 'manifest.json').read_text())
    if not encoded.get('complete'):
        raise ValueError('Complete context embeddings are required')
    for name, digest in encoded['output_hashes'].items():
        assert fingerprint(embeddings / name)['sha256'] == digest
    signature = {'data_sources': parent['signature']['sources'], 'model': parent['signature']['model'],
                 'embeddings': fingerprint(embeddings / 'manifest.json'),
                 'selection': fingerprint(selection / 'manifest.json'), 'pooling_author': pooling,
                 'max_posts': parent['signature']['max_posts'], 'long_posts_truncated': False, 'version': 1}
    if output.exists():
        existing = json.loads((output / 'manifest.json').read_text())
        if existing['signature'] != signature:
            raise ValueError('Author features have different sources')
        return existing
    if pooling == 'uniform_posts':
        values = np.load(embeddings / 'E_posts.npy', mmap_mode='r')
        rows = np.load(selection / 'post_author_rows.npy')
        keep = np.load(selection / 'content_counts.npy') > 0
    elif pooling == 'uniform_blocks':
        values = np.load(embeddings / 'E_units.npy', mmap_mode='r')
        rows = np.load(units_dir / 'author_rows.npy'); keep = np.ones(len(rows), bool)
    else:
        raise ValueError('Use uniform_posts or uniform_blocks')
    E = aggregate_blocks(values, rows, parent['authors'], keep)
    available = np.bincount(rows[keep], minlength=parent['authors'])
    with (selection / 'authors.csv').open(newline='') as f:
        authors = list(csv.DictReader(f))
    output.mkdir(parents=True)
    for split, part in (('train', slice(0, parent['n_train'])), ('test', slice(parent['n_train'], None))):
        np.save(output / f'E_{split}.npy', E[part])
        rows_split = [dict(a, selected_instances=str(n)) for a, n in zip(authors[part], available[part])]
        with (output / f'rows_{split}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_split[0]))
            writer.writeheader(); writer.writerows(rows_split)
    result = {'signature': signature, 'complete': True, 'n_train': parent['n_train'], 'n_test': parent['n_test'],
              'authors': parent['authors'], 'hidden_size': E.shape[1], 'blocks': len(values),
              'selected_posts': parent['selected_posts'], 'content_tokens': parent['content_tokens'],
              'content_identity_sha256': encoded['content_identity_sha256'],
              'empty_authors': [a['username'] for a, count in zip(authors, available) if not count],
              'output_hashes': {s: fingerprint(output / f'E_{s}.npy')['sha256'] for s in ('train', 'test')}}
    atomic_json(output / 'manifest.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    root = args.output_dir
    selection = root / 'selection'
    prepare_selection(selection)
    for mode in ('independent', 'packed'):
        prepare_units(selection, root / f'{mode}_units', mode)
    a = json.loads((root / 'independent_units/manifest.json').read_text())
    b = json.loads((root / 'packed_units/manifest.json').read_text())
    assert a['content_identity_sha256'] == b['content_identity_sha256']
    if args.prepare_only:
        return
    model_dir = ROOT / 'data/models/roberta-base'
    model_manifest = prepare_model(model_dir, offline=True)
    model, device, _ = load_encoder(model_dir, args.device)
    for mode in ('independent', 'packed'):
        extract_contexts(selection, root / f'{mode}_units', root / f'{mode}_embeddings',
                          model, device, model_manifest)
    prepare_author_features(selection, root / 'independent_embeddings', root / 'independent_units',
                             root / 'individual_posts', 'uniform_posts')
    prepare_author_features(selection, root / 'packed_embeddings', root / 'packed_units',
                             root / 'packed_posts', 'uniform_posts')
    prepare_author_features(selection, root / 'packed_embeddings', root / 'packed_units',
                             root / 'packed_blocks', 'uniform_blocks')


if __name__ == '__main__':
    main()
