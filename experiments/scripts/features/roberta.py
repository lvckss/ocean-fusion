#!/usr/bin/env python3
"""Frozen RoBERTa author embeddings, with deterministic coverage and resumption."""

import argparse
from collections import Counter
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

from features.tfidf import fingerprint, read_authors


ROOT = Path(__file__).resolve().parents[1]
for _variable, _directory in (('CUDA_CACHE_PATH', '.cuda-cache'),
                               ('HF_HOME', '.hf-cache'), ('TORCH_HOME', '.torch-cache')):
    os.environ.setdefault(_variable, str(ROOT / _directory))
MODEL_ID = 'FacebookAI/roberta-base'
MODEL_REVISION = 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'
DEFAULT_MODEL = ROOT / 'data/models/roberta-base'
DEFAULT_BLOCKS = ROOT / 'data/features/roberta_blocks_64x512'
DEFAULT_OUTPUT = ROOT / 'data/features/roberta_frozen'
DEFAULT_POSTS = ROOT / 'data/processed/posts_clean.csv'
SEED = 20261125


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as f:
        temporary = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    os.replace(temporary, path)


def prepare_model(model_dir=DEFAULT_MODEL, offline=False):
    from huggingface_hub import snapshot_download

    model_dir = Path(model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    source_path = model_dir / 'source.json'
    if source_path.exists():
        source = json.loads(source_path.read_text())
        if source['model_id'] != MODEL_ID or source['revision'] != MODEL_REVISION:
            raise ValueError('This directory is not the requested general RoBERTa model')
    elif offline:
        raise FileNotFoundError('Download the pinned model once before using --offline')
    else:
        source = {'model_id': MODEL_ID, 'revision': MODEL_REVISION,
                  'model_card': f'https://huggingface.co/{MODEL_ID}'}
        atomic_json(source_path, source)
    required = ('config.json', 'model.safetensors', 'tokenizer.json', 'vocab.json', 'merges.txt')
    if not all((model_dir / name).exists() for name in required):
        if offline:
            raise FileNotFoundError('The local model snapshot is incomplete')
        snapshot_download(
            MODEL_ID, revision=source['revision'], local_dir=str(model_dir), token=False,
            allow_patterns=[*required, 'tokenizer_config.json', 'special_tokens_map.json', 'README.md'])
    hashes = {name: fingerprint(model_dir / name)['sha256'] for name in required}
    manifest_path = model_dir / 'manifest.json'
    manifest = {**source, 'files_sha256': hashes}
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('The pinned model files have changed')
    atomic_json(manifest_path, manifest)
    return manifest


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    # Long posts are split explicitly; never truncate them in the tokenizer.
    tokenizer.model_max_length = 10**9
    return tokenizer


def block_priority(seed, username, number):
    """Original sampling priority, independent of the requested block budget."""
    key = json.dumps([int(seed), username, int(number)], ensure_ascii=True).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), 'big')


class AuthorBlocks:
    """Keep a uniform hash-priority sample of blocks over each complete history."""

    def __init__(self, names, bos, eos, special_ids, max_tokens=512, max_blocks=64, seed=SEED):
        if not 3 <= max_tokens <= 512 or max_blocks < 1:
            raise ValueError('Use 3..512 tokens and at least one block per author')
        self.names = list(names)
        if len(set(self.names)) != len(self.names) or any(not name for name in self.names):
            raise ValueError('Author names must be nonempty and unique')
        self.bos, self.eos, self.special_ids = bos, eos, set(special_ids)
        self.max_tokens, self.max_blocks, self.seed = max_tokens, max_blocks, seed
        self.buffers = {name: [] for name in names}
        self.heaps = {name: [] for name in names}
        self.candidates, self.posts, self.tokens = Counter(), Counter(), Counter()

    def _emit(self, name):
        content = self.buffers[name]
        self.buffers[name] = []
        if not any(token not in self.special_ids for token in content):
            return
        number = self.candidates[name]
        self.candidates[name] += 1
        priority = block_priority(self.seed, name, number)
        value = (-priority, -number, np.asarray([self.bos, *content, self.eos], dtype=np.int32))
        heap = self.heaps[name]
        if len(heap) < self.max_blocks:
            heapq.heappush(heap, value)
        elif value[:2] > heap[0][:2]:
            heapq.heapreplace(heap, value)

    def add_post(self, name, tokens):
        if name not in self.buffers:
            raise ValueError(f'Unknown author: {name}')
        self.posts[name] += 1
        self.tokens[name] += sum(token not in self.special_ids for token in tokens)
        stream = [*tokens, self.eos]
        position = 0
        while position < len(stream):
            capacity = self.max_tokens - 2 - len(self.buffers[name])
            end = min(position + capacity, len(stream))
            self.buffers[name].extend(stream[position:end])
            position = end
            if len(self.buffers[name]) == self.max_tokens - 2:
                self._emit(name)

    def finish(self):
        for name in self.names:
            self._emit(name)
        return {name: [(-entry[1], entry[2]) for entry in sorted(heap, key=lambda x: -x[1])]
                for name, heap in self.heaps.items()}


def prepare_blocks(model_dir=DEFAULT_MODEL, output_dir=DEFAULT_BLOCKS,
                   max_blocks=64, max_tokens=512, seed=SEED, offline=False,
                   posts_path=DEFAULT_POSTS):
    from importlib.metadata import version
    model_manifest = prepare_model(model_dir, offline)
    tokenizer = load_tokenizer(model_dir)
    train = read_authors(ROOT / 'data/authors_train.csv', 'train')
    test = read_authors(ROOT / 'data/authors_test.csv', 'test')
    authors = train + test
    posts_path = Path(posts_path)
    sources = [fingerprint(p) for p in (posts_path,
                                       ROOT / 'data/authors_train.csv', ROOT / 'data/authors_test.csv')]
    signature = {'model': model_manifest, 'sources': sources, 'max_blocks': max_blocks,
                 'max_tokens': max_tokens, 'seed': seed,
                 'packing': 'posts separated by EOS, long posts split without truncation',
                 'sampling': 'uniform hash priority over all candidate blocks per author',
                 'versions': {p: version(p) for p in ('transformers', 'tokenizers')}, 'version': 1}
    output_dir = Path(output_dir)
    if output_dir.exists():
        manifest = json.loads((output_dir / 'manifest.json').read_text())
        if manifest['signature'] != signature:
            raise ValueError('Block cache differs from requested inputs or settings; choose another path')
        print(f'Bloques reutilizados: {manifest["blocks"]:,}', flush=True)
        return manifest
    packer = AuthorBlocks([a['username'] for a in authors], tokenizer.bos_token_id,
                           tokenizer.eos_token_id, tokenizer.all_special_ids,
                           max_tokens, max_blocks, seed)
    started = time.monotonic()
    pending_names, pending_bodies = [], []

    def consume():
        encoded = tokenizer(pending_bodies, add_special_tokens=False, truncation=False,
                            return_attention_mask=False, return_token_type_ids=False)['input_ids']
        for name, ids in zip(pending_names, encoded):
            packer.add_post(name, ids)
        pending_names.clear()
        pending_bodies.clear()

    csv.field_size_limit(10**8)
    with posts_path.open(newline='', encoding='utf-8-sig') as f:
        for number, row in enumerate(csv.DictReader(f), 1):
            pending_names.append(row['username'])
            pending_bodies.append(row['body'])
            if len(pending_names) == 1024:
                consume()
            if number % 100000 == 0:
                print(f'Tokenizados {number:,} posts; bloques candidatos {sum(packer.candidates.values()):,}', flush=True)
        if pending_names:
            consume()
    selected = packer.finish()
    n_blocks = sum(len(blocks) for blocks in selected.values())
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.roberta-blocks-', dir=output_dir.parent))
    try:
        ids = np.lib.format.open_memmap(work / 'input_ids.npy', mode='w+', dtype=np.int32,
                                       shape=(n_blocks, max_tokens))
        ids[:] = tokenizer.pad_token_id
        lengths, rows, numbers = [], [], []
        row_stats = []
        index = 0
        for author_row, author in enumerate(authors):
            name = author['username']
            selected_tokens = 0
            for block_number, block in selected[name]:
                ids[index, :len(block)] = block
                lengths.append(len(block))
                rows.append(author_row)
                numbers.append(block_number)
                selected_tokens += sum(int(token) not in packer.special_ids for token in block)
                index += 1
            row_stats.append({'author_row': author_row, 'username': name,
                              'split': author['source_split'], 'source_author_row': author['source_author_row'],
                              'posts': packer.posts[name], 'content_tokens': packer.tokens[name],
                              'candidate_blocks': packer.candidates[name],
                              'selected_blocks': len(selected[name]), 'selected_tokens': selected_tokens})
        ids.flush()
        del ids
        np.save(work / 'lengths.npy', np.asarray(lengths, dtype=np.int16))
        np.save(work / 'author_rows.npy', np.asarray(rows, dtype=np.int32))
        np.save(work / 'block_numbers.npy', np.asarray(numbers, dtype=np.int32))
        with (work / 'authors.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row_stats[0]))
            writer.writeheader(); writer.writerows(row_stats)
        manifest = {'signature': signature, 'blocks': n_blocks, 'n_train': len(train),
                    'n_test': len(test), 'pad_token_id': tokenizer.pad_token_id,
                    'special_ids': tokenizer.all_special_ids,
                    'elapsed_seconds': round(time.monotonic() - started, 2),
                    'authors_without_blocks': [r['username'] for r in row_stats if not r['selected_blocks']]}
        atomic_json(work / 'manifest.json', manifest)
        os.rename(work, output_dir)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(f'Bloques preparados: {n_blocks:,}; autores {len(authors)}', flush=True)
    return manifest


def load_encoder(model_dir, device='auto'):
    import torch
    from transformers import RobertaModel

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu only for a deliberate CPU run')
    dtype = torch.float16 if device == 'cuda' else torch.float32
    model = RobertaModel.from_pretrained(str(model_dir), local_files_only=True,
                                         use_safetensors=True, add_pooling_layer=False,
                                         dtype=dtype, attn_implementation='sdpa')
    model.eval().requires_grad_(False)
    model.to(device)
    return model, device, dtype


def pooled_blocks(model, input_ids, lengths, special_ids, device):
    import torch
    width = int(np.max(lengths))
    ids = torch.as_tensor(np.asarray(input_ids[:, :width]).copy(), dtype=torch.long, device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.as_tensor(lengths, device=device)[:, None]
    with torch.inference_mode():
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        content_mask = mask.clone()
        for token_id in special_ids:
            content_mask &= ids != token_id
        denominator = content_mask.sum(dim=1, keepdim=True)
        if (denominator == 0).any():
            raise ValueError('A block contains no non-special content tokens')
        pooled = (hidden * content_mask.unsqueeze(-1)).sum(dim=1) / denominator
    return pooled.cpu().numpy()


def aggregate_blocks(embeddings, author_rows, n_authors, keep=None):
    """Uniform block mean then author L2; block vectors themselves stay unnormalized."""
    embeddings = np.asarray(embeddings)
    rows = np.asarray(author_rows)
    if embeddings.ndim != 2 or rows.shape != (len(embeddings),):
        raise ValueError('Expected aligned block embeddings and author rows')
    if not np.isfinite(embeddings).all() or np.any((rows < 0) | (rows >= n_authors)):
        raise ValueError('Invalid block vectors or author indices')
    keep = np.ones(len(rows), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    if keep.shape != rows.shape:
        raise ValueError('Block mask is not aligned')
    sums = np.zeros((n_authors, embeddings.shape[1]), dtype=np.float64)
    np.add.at(sums, rows[keep], embeddings[keep])
    counts = np.bincount(rows[keep], minlength=n_authors)
    means = sums / np.maximum(counts, 1)[:, None]
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    return (means / np.where(norms > 0, norms, 1)).astype(np.float32)


def benchmark(model_dir=DEFAULT_MODEL, batch_size=16, device='cuda', offline=False):
    import torch

    prepare_model(model_dir, offline)
    tokenizer = load_tokenizer(model_dir)
    model, device, dtype = load_encoder(model_dir, device)
    content = tokenizer.encode('I enjoy reading, talking to friends and planning my day. ',
                               add_special_tokens=False)
    content = (content * (510 // len(content) + 1))[:510]
    ids = np.tile(np.asarray([tokenizer.bos_token_id, *content, tokenizer.eos_token_id], dtype=np.int32),
                  (batch_size, 1))
    lengths = np.full(batch_size, 512)
    for _ in range(2):
        pooled_blocks(model, ids, lengths, tokenizer.all_special_ids, device)
    if device == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for _ in range(10):
        embeddings = pooled_blocks(model, ids, lengths, tokenizer.all_special_ids, device)
    if device == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    report = {'device': device, 'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
              'dtype': str(dtype), 'batch_size': batch_size, 'max_tokens': 512,
              'embedding_shape': list(embeddings.shape), 'seconds': elapsed,
              'blocks_per_second': 10 * batch_size / elapsed,
              'peak_vram_gib': torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else None}
    print(json.dumps(report, indent=2), flush=True)
    return report


def extract_embeddings(model_dir=DEFAULT_MODEL, blocks_dir=DEFAULT_BLOCKS,
                        output_dir=DEFAULT_OUTPUT, batch_size=16, device='cuda', offline=False,
                        max_blocks=64, max_tokens=512, seed=SEED, posts_path=DEFAULT_POSTS):
    import fcntl

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / '.extract.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another extraction is already writing this cache; let it finish first') from exc
        return _extract_embeddings(model_dir, blocks_dir, output_dir, batch_size, device,
                                    offline, max_blocks, max_tokens, seed, posts_path)


def _extract_embeddings(model_dir, blocks_dir, output_dir, batch_size, device,
                         offline, max_blocks, max_tokens, seed, posts_path):
    import torch
    from importlib.metadata import version

    block_manifest = prepare_blocks(model_dir, blocks_dir, max_blocks, max_tokens, seed, offline,
                                    posts_path=posts_path)
    blocks_dir, output_dir = Path(blocks_dir), Path(output_dir)
    model, device, dtype = load_encoder(model_dir, device)
    signature = {'block_manifest_sha256': fingerprint(blocks_dir / 'manifest.json')['sha256'],
                 'data_sources': block_manifest['signature']['sources'],
                 'max_blocks': max_blocks, 'max_tokens': max_tokens, 'seed': seed,
                 'model': block_manifest['signature']['model'],
                 'pooling_tokens': 'mean last-hidden non-special non-padding tokens',
                 'pooling_author': 'uniform mean of selected block embeddings, then per-author L2',
                 'dtype': str(dtype), 'device': device,
                 'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
                 'cuda_runtime': torch.version.cuda,
                 'device_capability': list(torch.cuda.get_device_capability()) if device == 'cuda' else None,
                 'versions': {p: version(p) for p in ('torch', 'transformers', 'tokenizers', 'numpy')},
                 'block_storage': 'float32 token-pooled vectors before author aggregation',
                 'version': 2}
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['signature'] != signature:
            raise ValueError('Embedding cache differs or predates individual block storage; choose a new output directory')
        if manifest['complete']:
            print('Embeddings completos reutilizados.', flush=True)
            return manifest
    else:
        manifest = {'signature': signature, 'complete': False, 'n_train': block_manifest['n_train'],
                    'n_test': block_manifest['n_test'], 'hidden_size': model.config.hidden_size}
        atomic_json(manifest_path, manifest)
    checkpoints = output_dir / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    block_checkpoints = output_dir / 'block_checkpoints'
    block_checkpoints.mkdir(exist_ok=True)
    with (blocks_dir / 'authors.csv').open(newline='') as f:
        authors = list(csv.DictReader(f))
    selected = np.asarray([int(r['selected_blocks']) for r in authors])
    ids = np.load(blocks_dir / 'input_ids.npy', mmap_mode='r')
    lengths = np.load(blocks_dir / 'lengths.npy')
    author_rows = np.load(blocks_dir / 'author_rows.npy')
    offsets = np.r_[0, np.cumsum(selected)]
    np.testing.assert_array_equal(author_rows, np.repeat(np.arange(len(authors)), selected))
    block_vectors = np.empty((len(author_rows), model.config.hidden_size), dtype=np.float32)
    complete = np.asarray([(checkpoints / f'{i:04d}.npy').exists() for i in range(len(authors))])
    for i in np.flatnonzero(complete):
        try:
            vector = np.load(checkpoints / f'{i:04d}.npy')
            complete[i] = vector.shape == (model.config.hidden_size,) and np.isfinite(vector).all()
            if selected[i] and not np.isclose(np.linalg.norm(vector), 1, atol=1e-5):
                complete[i] = False
            blocks = np.load(block_checkpoints / f'{i:04d}.npy')
            if blocks.shape != (selected[i], model.config.hidden_size) or not np.isfinite(blocks).all():
                complete[i] = False
            if complete[i]:
                block_vectors[offsets[i]:offsets[i+1]] = blocks
        except (OSError, ValueError):
            complete[i] = False
    for i in np.flatnonzero(selected == 0):
        np.save(checkpoints / f'{i:04d}.npy', np.zeros(model.config.hidden_size, dtype=np.float32))
        np.save(block_checkpoints / f'{i:04d}.npy', np.empty((0, model.config.hidden_size), dtype=np.float32))
        complete[i] = True
    pending = np.flatnonzero(~complete[author_rows])
    sums = np.zeros((len(authors), model.config.hidden_size), dtype=np.float64)
    counts = np.zeros(len(authors), dtype=np.int32)
    started = time.monotonic()
    position = 0
    current_batch = batch_size
    print(f'GPU {signature["gpu"]}; bloques pendientes {len(pending):,}; autores completos {complete.sum()}', flush=True)
    while position < len(pending):
        chosen = pending[position:position + current_batch]
        try:
            embeddings = pooled_blocks(model, ids[chosen], lengths[chosen],
                                         block_manifest['special_ids'], device)
        except torch.cuda.OutOfMemoryError:
            if device != 'cuda' or current_batch == 1:
                raise
            current_batch = max(1, current_batch // 2)
            torch.cuda.empty_cache()
            print(f'Batch reducido por VRAM: {current_batch}', flush=True)
            continue
        block_vectors[chosen] = embeddings
        for row, vector in zip(author_rows[chosen], embeddings):
            sums[row] += vector
            counts[row] += 1
            if counts[row] == selected[row]:
                mean = sums[row] / counts[row]
                norm = np.linalg.norm(mean)
                if not norm or not np.isfinite(mean).all():
                    raise ValueError(f'Invalid author embedding: {authors[row]["username"]}')
                vector = (mean / norm).astype(np.float32)
                temp = checkpoints / f'.{row:04d}.npy'
                block_temp = block_checkpoints / f'.{row:04d}.npy'
                np.save(block_temp, block_vectors[offsets[row]:offsets[row+1]])
                os.replace(block_temp, block_checkpoints / f'{row:04d}.npy')
                np.save(temp, vector)
                os.replace(temp, checkpoints / f'{row:04d}.npy')
                complete[row] = True
        position += len(chosen)
        if position % (current_batch * 32) == 0 or position == len(pending):
            elapsed = time.monotonic() - started
            print(f'RoBERTa: {position:,}/{len(pending):,} bloques; '
                  f'{complete.sum()}/{len(authors)} autores; {position/max(elapsed, 1e-9):.1f} bloques/s', flush=True)
    if not complete.all():
        raise AssertionError('Some authors have no completed embedding checkpoint')
    E = np.stack([np.load(checkpoints / f'{i:04d}.npy') for i in range(len(authors))])
    if not np.isfinite(E).all():
        raise AssertionError('Nonfinite embeddings')
    np.testing.assert_array_equal(E, aggregate_blocks(block_vectors, author_rows, len(authors)))
    np.save(output_dir / '.E_blocks.npy', block_vectors)
    os.replace(output_dir / '.E_blocks.npy', output_dir / 'E_blocks.npy')
    for filename in ('author_rows.npy', 'block_numbers.npy', 'lengths.npy'):
        shutil.copyfile(blocks_dir / filename, output_dir / filename)
    n_train = block_manifest['n_train']
    for name, values, rows in (('train', E[:n_train], authors[:n_train]),
                                ('test', E[n_train:], authors[n_train:])):
        np.save(output_dir / f'E_{name}.npy', values)
        with (output_dir / f'rows_{name}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    manifest.update(complete=True, authors=len(authors), blocks=block_manifest['blocks'],
                    last_run_seconds=round(time.monotonic() - started, 2),
                    batch_size_requested=batch_size, batch_size_used=current_batch,
                    empty_authors=block_manifest['authors_without_blocks'],
                    blocks_seconds=block_manifest['elapsed_seconds'],
                    block_embeddings={'file': 'E_blocks.npy', 'shape': list(block_vectors.shape),
                                      'dtype': 'float32', 'normalized': False,
                                      'hashes': {name: fingerprint(output_dir / name)['sha256'] for name in
                                                 ('E_blocks.npy', 'author_rows.npy', 'block_numbers.npy', 'lengths.npy')}},
                    output_hashes={name: fingerprint(output_dir / f'E_{name}.npy')['sha256']
                                   for name in ('train', 'test')})
    atomic_json(manifest_path, manifest)
    print(f'Embeddings completos: {E.shape}; salida {output_dir}', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--blocks-dir', type=Path, default=DEFAULT_BLOCKS)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--posts', type=Path, default=DEFAULT_POSTS)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-blocks', type=int, default=64)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--device', choices=('cuda', 'cpu', 'auto'), default='cuda')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--prepare-model', action='store_true')
    parser.add_argument('--prepare-blocks', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    if args.prepare_model:
        print(json.dumps(prepare_model(args.model_dir, args.offline), indent=2))
    elif args.benchmark:
        benchmark(args.model_dir, args.batch_size, args.device, args.offline)
    elif args.prepare_blocks:
        prepare_blocks(args.model_dir, args.blocks_dir, args.max_blocks,
                       args.max_tokens, args.seed, args.offline, posts_path=args.posts)
    else:
        extract_embeddings(args.model_dir, args.blocks_dir, args.output_dir,
                           args.batch_size, args.device, args.offline,
                           args.max_blocks, args.max_tokens, args.seed, posts_path=args.posts)


if __name__ == '__main__':
    main()
