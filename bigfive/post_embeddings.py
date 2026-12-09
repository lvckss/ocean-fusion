"""Frozen per-publication encoders, length-aware CUDA batches and durable memmaps.

No labels, author pooling, model fitting, sampling or corpus edits. LUAR always
receives [batch, 1, tokens]: each publication is its own independent episode.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import fcntl
import gc
import hashlib
from importlib.metadata import version
import json
import mmap
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'data/features_v3/post_embeddings'
SPECS = {
    'big5_mpnet': {
        'repo': 'NextGen-Institute/big5-personality-mpnet',
        'revision': 'a5f38902e2b51064a8f90aa20f19d7f49956decc',
        'dimension': 768, 'max_length': 384, 'pooling': 'masked_mean_l2',
    },
    'mpnet': {
        'repo': 'sentence-transformers/all-mpnet-base-v2',
        'revision': 'e8c3b32edf5434bc2275fc9bab85f82640a19130',
        'dimension': 768, 'max_length': 384, 'pooling': 'masked_mean_l2',
    },
    'luar': {
        'repo': 'rrivera1849/LUAR-MUD-MV-Qwen',
        'revision': '9dea156891cbd054f8254ffea1690a9aafa0a2e2',
        'dimension': 512, 'max_length': 40960,
        'pooling': 'official_forward_multi_singleton_episode_including_learned_head',
    },
    'qwen3': {
        'repo': 'Qwen/Qwen3-Embedding-0.6B',
        'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
        'dimension': 1024, 'max_length': 32768, 'pooling': 'last_token_l2',
    },
}
INDEX_DTYPE = np.dtype([('source_post_id', '<i8'), ('author_index', '<i4'),
                        ('author_post_index', '<i4')])
STOP = False


def fingerprint(path):
    path = Path(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': digest}


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def lock(path):
    with Path(path).open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another extraction owns {path}') from None
        yield


def prepare_inputs(root=ROOT, output=DEFAULT_OUTPUT):
    """Copy exact body bytes and stable row/author indices; originals stay read-only."""
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with lock(output / '.inputs.lock'):
        paths = [root / 'data/processed_v3/posts_clean.csv', root / 'data/authors_train.csv',
                 root / 'data/authors_test.csv', root / 'data/processed_v3/summary.json']
        signature = {'version': 1, 'sources': [fingerprint(p) for p in paths],
                     'row_order': 'processed_v3 CSV order, zero-based embedding row',
                     'author_order': 'train CSV order followed by test CSV order',
                     'body_encoding': 'UTF-8; exact CSV-decoded text, no normalization',
                     'post_cap': None, 'labels_read': False}
        target = output / 'inputs'
        if target.exists():
            manifest = json.loads((target / 'manifest.json').read_text())
            if manifest['signature'] != signature or not manifest['complete']:
                raise ValueError('Input cache differs from current corpus/splits')
            for name, info in manifest['files'].items():
                actual = fingerprint(target / name)
                if (actual['sha256'], actual['bytes']) != (info['sha256'], info['bytes']):
                    raise ValueError(f'Input cache is damaged: {name}')
            return manifest
        summary = json.loads(paths[-1].read_text())
        n = summary['clean_posts']
        authors, lookup = [], {}
        for split in ('train', 'test'):
            with (root / f'data/authors_{split}.csv').open(newline='', encoding='utf-8-sig') as stream:
                for source_row, row in enumerate(csv.DictReader(stream)):
                    name = row['username']
                    if not name or name in lookup:
                        raise ValueError('Author names must be nonempty and unique')
                    lookup[name] = len(authors)
                    authors.append({'author_index': len(authors), 'username': name,
                                    'split': split, 'source_author_row': source_row, 'clean_posts': 0})
        work = Path(tempfile.mkdtemp(prefix='.inputs-', dir=output))
        try:
            index = np.lib.format.open_memmap(work / 'post_index.npy', mode='w+', dtype=INDEX_DTYPE, shape=(n,))
            offsets = np.lib.format.open_memmap(work / 'body_offsets.npy', mode='w+', dtype='<i8', shape=(n+1,))
            csv.field_size_limit(10**8)
            previous_id = 0
            with paths[0].open(newline='', encoding='utf-8-sig') as stream, (work / 'bodies.utf8').open('wb') as bodies:
                for i, row in enumerate(csv.DictReader(stream)):
                    if i >= n or not row['body'].strip():
                        raise ValueError('Unexpected post count or empty body')
                    post_id = int(row['source_post_id'])
                    if post_id <= previous_id:
                        raise ValueError('Source post IDs must be increasing and unique')
                    previous_id = post_id
                    author = authors[lookup[row['username']]]
                    index[i] = (post_id, author['author_index'], author['clean_posts'])
                    author['clean_posts'] += 1
                    offsets[i] = bodies.tell()
                    bodies.write(row['body'].encode('utf-8'))
                    if (i+1) % 500_000 == 0:
                        print(f'Índice: {i+1:,}/{n:,} publicaciones', flush=True)
                if i+1 != n:
                    raise ValueError('Corpus row count differs from summary')
                offsets[n] = bodies.tell()
                bodies.flush(); os.fsync(bodies.fileno())
            for split in ('train', 'test'):
                actual = sum(a['clean_posts'] for a in authors if a['split'] == split)
                if actual != summary['by_split'][split]['clean_posts']:
                    raise ValueError('Split coverage differs from corpus summary')
            with (work / 'authors.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(authors[0]))
                writer.writeheader(); writer.writerows(authors)
            index.flush(); offsets.flush(); del index, offsets
            files = {p.name: fingerprint(p) for p in work.iterdir()}
            # Physical cache path is deliberately excluded from content identity.
            files = {name: {k: v for k, v in info.items() if k != 'path'} for name, info in files.items()}
            manifest = {'signature': signature, 'posts': n, 'authors': len(authors), 'complete': True,
                        'by_split': summary['by_split'], 'files': files}
            atomic_json(work / 'manifest.json', manifest)
            os.replace(work, target)
            return manifest
        finally:
            if work.exists():
                shutil.rmtree(work)


class PostCorpus:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / 'manifest.json').read_text())
        self.index = np.load(self.path / 'post_index.npy', mmap_mode='r')
        self.offsets = np.load(self.path / 'body_offsets.npy', mmap_mode='r')
        self.stream = (self.path / 'bodies.utf8').open('rb')
        self.bodies = mmap.mmap(self.stream.fileno(), 0, access=mmap.ACCESS_READ)

    def texts(self, rows):
        return [self.bodies[int(self.offsets[i]):int(self.offsets[i+1])].decode('utf-8') for i in rows]

    def close(self):
        self.bodies.close(); self.stream.close()


class EmbeddingStore:
    """Commit data before completion flags; an interrupted chunk is recomputed."""
    def __init__(self, path, n, dimension, signature):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        manifest_path = self.path / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['signature'] != signature:
                raise ValueError(f'Extraction settings changed: {self.path}')
        else:
            manifest = {'signature': signature, 'shape': [n, dimension], 'dtype': 'float16',
                        'complete': False, 'completed_posts': 0}
            # The manifest is committed last: partial initialization can safely restart.
            for name, dtype, shape in [('embeddings.npy', '<f2', (n, dimension)),
                                       ('raw_token_lengths.npy', '<u4', (n,)), ('done.npy', '?', (n,))]:
                array = np.lib.format.open_memmap(self.path / name, mode='w+', dtype=dtype, shape=shape)
                if name != 'embeddings.npy':
                    array[:] = 0
                array.flush(); del array
            atomic_json(manifest_path, manifest)
        self.manifest = manifest
        self.embeddings = np.load(self.path / 'embeddings.npy', mmap_mode='r+')
        self.lengths = np.load(self.path / 'raw_token_lengths.npy', mmap_mode='r+')
        self.done = np.load(self.path / 'done.npy', mmap_mode='r+')
        if self.embeddings.shape != (n, dimension) or self.embeddings.dtype != np.float16:
            raise ValueError('Invalid embedding memmap')
        if self.done.shape != (n,) or self.lengths.shape != (n,):
            raise ValueError('Invalid row metadata')
        self.completed = int(np.count_nonzero(self.done))
        for start in range(0, n, 65536):
            used = self.done[start:start+65536]
            if used.any():
                values = self.embeddings[start:start+65536][used].astype(np.float32)
                if not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=1) < .9):
                    raise ValueError('Committed rows contain invalid vectors')
        self.descriptors = {name: os.open(self.path / name, os.O_RDWR)
                            for name in ('embeddings.npy', 'raw_token_lengths.npy', 'done.npy')}

    def commit(self, rows, vectors, lengths):
        rows = np.asarray(rows)
        values = np.asarray(vectors, dtype=np.float16)
        if values.shape != (len(rows), self.embeddings.shape[1]) or not np.isfinite(values).all():
            raise ValueError('Encoder returned invalid embeddings')
        if len(set(rows.tolist())) != len(rows) or self.done[rows].any():
            raise ValueError('Attempt to commit repeated/already completed rows')
        norms = np.linalg.norm(values.astype(np.float32), axis=1)
        if not np.all((norms > .99) & (norms < 1.01)):
            raise ValueError('Expected normalized nonzero embeddings')
        self.embeddings[rows] = values; self.lengths[rows] = lengths
        self.embeddings.flush(); self.lengths.flush()
        os.fsync(self.descriptors['embeddings.npy']); os.fsync(self.descriptors['raw_token_lengths.npy'])
        self.done[rows] = True
        self.done.flush(); os.fsync(self.descriptors['done.npy'])
        self.completed += len(rows)

    def report(self, **runtime):
        maximum = self.manifest['signature']['model']['max_length']
        self.manifest.update(completed_posts=self.completed, complete=self.completed == len(self.done),
                             truncated_posts=int(np.count_nonzero(self.lengths[self.done] > maximum)),
                             runtime=runtime)
        atomic_json(self.path / 'manifest.json', self.manifest)

    def close(self):
        for descriptor in self.descriptors.values():
            os.close(descriptor)


class CudaEncoder:
    def __init__(self, name, model_root, *, token_budget=None, max_batch_size=512):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; run outside the filesystem/GPU sandbox')
        self.name, self.spec = name, SPECS[name]
        self.folder = Path(model_root) / name
        source = json.loads((self.folder / 'source.json').read_text())
        if source['model_id'] != self.spec['repo'] or source['revision'] != self.spec['revision']:
            raise ValueError('Local model differs from pinned revision')
        self.dtype = torch.float16 if 'mpnet' in name else (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        self.max_batch_size = max_batch_size
        self.token_budget = token_budget or (32768 if 'mpnet' in name else 16384)
        self.tokenizer = AutoTokenizer.from_pretrained(self.folder, local_files_only=True, trust_remote_code=False)
        self.tokenizer.padding_side = 'left' if name == 'qwen3' else 'right'
        self.tokenizer.truncation_side = 'right'
        self.tokenizer.model_max_length = 10**12  # explicit, audited truncation below
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {'local_files_only': True, 'trust_remote_code': name == 'luar', 'dtype': self.dtype}
        if name == 'qwen3':
            kwargs['attn_implementation'] = 'sdpa'
        if name == 'luar':
            # The released class predates Transformers 5 and omits post_init,
            # so its generic from_pretrained loader fails on tied-weight metadata.
            # Instantiate the unchanged official class, then load EVERY checkpoint
            # key strictly. This changes neither its architecture nor its weights.
            from safetensors.torch import load_file
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            model_class = get_class_from_dynamic_module('model.LUAR', str(self.folder), local_files_only=True)
            config_class = get_class_from_dynamic_module('config.LUARMVConfig', str(self.folder), local_files_only=True)
            config = config_class.from_pretrained(self.folder, local_files_only=True)
            # CPU construction also initializes nonpersistent rotary buffers;
            # creating everything on meta would leave those absent from state.
            self.model = model_class(config)
            state = load_file(str(self.folder / 'model.safetensors'), device='cpu')
            self.model.load_state_dict(state, strict=True, assign=True)
            del state
            self.model = self.model.to(device='cuda', dtype=self.dtype).eval()
        else:
            self.model = AutoModel.from_pretrained(self.folder, **kwargs).eval().cuda()
        if name == 'luar':
            # Use the released custom head, not a bare Qwen backbone.
            self.model.transformer.set_attn_implementation('sdpa')
            self.model.transformer.config.use_cache = False
        self.model.config.use_cache = False
        self.model.requires_grad_(False)
        self.gpu = torch.cuda.get_device_name(0)
        self.oom_retries = 0
        self.files = {str(p.relative_to(self.folder)): fingerprint(p)['sha256']
                      for p in sorted(self.folder.rglob('*'))
                      if p.is_file() and '.cache' not in p.parts and
                      (p.suffix in ('.safetensors', '.py', '.json', '.txt') or p.name == 'README.md')}

    def tokenize(self, texts):
        encoded = self.tokenizer(texts, padding=False, truncation=True, max_length=self.spec['max_length'],
                                 return_attention_mask=True, return_token_type_ids=False)
        records = [{'input_ids': ids, 'attention_mask': mask}
                   for ids, mask in zip(encoded['input_ids'], encoded['attention_mask'])]
        lengths = np.asarray([len(record['input_ids']) for record in records], dtype=np.uint32)
        # Only potentially truncated posts need a second, untruncated tokenization.
        candidates = np.flatnonzero(lengths == self.spec['max_length'])
        if len(candidates):
            full = self.tokenizer([texts[i] for i in candidates], truncation=False,
                                  return_attention_mask=False, return_token_type_ids=False)['input_ids']
            lengths[candidates] = [len(ids) for ids in full]
        return records, lengths

    def forward(self, records):
        import torch
        import torch.nn.functional as F
        batch = self.tokenizer.pad(records, padding=True, return_tensors='pt')
        batch = {key: value.pin_memory().to('cuda', non_blocking=True) for key, value in batch.items()}
        with torch.inference_mode():
            if self.name == 'luar':
                result = self.model(input_ids=batch['input_ids'][:, None, :],
                                    attention_mask=batch['attention_mask'][:, None, :], output_type='multi')[:, 0]
            else:
                hidden = self.model(**batch).last_hidden_state
                if self.name == 'qwen3':
                    result = hidden[:, -1]  # documented last-token pooling with left padding
                else:
                    mask = batch['attention_mask'].unsqueeze(-1).float()
                    result = (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            result = F.normalize(result.float(), p=2, dim=-1)
            return result.to(torch.float16).cpu().numpy()

    def encode(self, records):
        import torch
        order = np.argsort([len(record['input_ids']) for record in records], kind='stable')
        output = np.empty((len(records), self.spec['dimension']), dtype=np.float16)
        position = 0
        while position < len(order):
            size, longest = 0, 0
            while position+size < len(order) and size < self.max_batch_size:
                candidate = len(records[order[position+size]]['input_ids'])
                if size and (candidate*(size+1) > self.token_budget or (candidate**2)*(size+1) > 16_777_216):
                    break
                longest = candidate; size += 1
            while True:
                selected = order[position:position+size]
                try:
                    values = self.forward([records[i] for i in selected])
                    output[selected] = values
                    break
                except torch.cuda.OutOfMemoryError:
                    self.oom_retries += 1
                    gc.collect(); torch.cuda.empty_cache()
                    if size == 1:
                        raise RuntimeError(f'One post with {longest} tokens exceeds GPU memory; no shorter truncation was applied') from None
                    size = max(1, size//2)
                    self.token_budget = max(1, min(self.token_budget, longest*size))
                    self.max_batch_size = min(self.max_batch_size, size)
            position += size
        return output


def extract(name, corpus, output, model_root, *, chunk_size=8192, token_budget=None, max_batch_size=512):
    """Full corpus; independent posts; exact common row order for all models."""
    import torch
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with lock(output / '.extract.lock'):
        encoder = CudaEncoder(name, model_root, token_budget=token_budget, max_batch_size=max_batch_size)
        signature = {'version': 1, 'model': SPECS[name], 'model_files_sha256': encoder.files,
                     'inputs_manifest_sha256': fingerprint(corpus.path / 'manifest.json')['sha256'],
                     'inference_source_sha256': fingerprint(Path(__file__))['sha256'],
                     'compute_dtype': str(encoder.dtype), 'output_dtype': 'float16',
                     'padding_side': encoder.tokenizer.padding_side, 'truncation_side': 'right',
                     'prompt': None, 'chat_template': False, 'luar_episode_posts': 1 if name == 'luar' else None,
                     'versions': {package: version(package) for package in ('torch', 'transformers', 'tokenizers', 'numpy', 'einops')}}
        store = EmbeddingStore(output, len(corpus.index), SPECS[name]['dimension'], signature)
        started, already = time.monotonic(), store.completed
        pending = np.flatnonzero(~store.done)
        print(f'{name}: CUDA {encoder.gpu}; pendientes {len(pending):,}/{len(store.done):,}', flush=True)
        try:
            # A single prefetch thread overlaps Rust tokenization/decoding with CUDA.
            def prepare(rows):
                return rows, encoder.tokenize(corpus.texts(rows))
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = None
                for start in range(0, len(pending), chunk_size):
                    if STOP:
                        break
                    if future is None:
                        future = pool.submit(prepare, pending[start:start+chunk_size])
                    rows, (records, lengths) = future.result()
                    next_rows = pending[start+chunk_size:start+2*chunk_size]
                    future = pool.submit(prepare, next_rows) if len(next_rows) else None
                    vectors = encoder.encode(records)
                    store.commit(rows, vectors, lengths)
                    elapsed = time.monotonic()-started
                    speed = (store.completed-already)/max(elapsed, 1e-9)
                    eta = (len(store.done)-store.completed)/max(speed, 1e-9)
                    runtime = {'gpu': encoder.gpu, 'posts_per_second': speed, 'session_seconds': elapsed,
                               'session_initial_posts': already, 'eta_seconds': eta,
                               'token_budget': encoder.token_budget, 'max_batch_size': encoder.max_batch_size,
                               'oom_retries': encoder.oom_retries,
                               'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated()}
                    store.report(**runtime)
                    print(f'{name}: {store.completed:,}/{len(store.done):,}; {speed:.1f} posts/s; ETA {eta/60:.1f} min', flush=True)
            runtime = dict(store.manifest.get('runtime', {}))
            runtime.update(gpu=encoder.gpu, interrupted=bool(STOP), session_seconds=time.monotonic()-started)
            store.report(**runtime)
            return store.manifest
        finally:
            store.close()
            del encoder
            gc.collect(); torch.cuda.empty_cache()


def main():
    global STOP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=list(SPECS), default=list(SPECS))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--model-root', type=Path, default=ROOT / 'data/models/post_embeddings')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--chunk-size', type=int, default=8192)
    parser.add_argument('--token-budget', type=int)
    parser.add_argument('--max-batch-size', type=int, default=512)
    args = parser.parse_args()
    if args.chunk_size < 1 or args.max_batch_size < 1 or (args.token_budget is not None and args.token_budget < 1):
        parser.error('Batch settings must be positive')
    os.environ.setdefault('HF_HOME', str(ROOT / '.hf-cache'))
    os.environ.setdefault('HF_MODULES_CACHE', str(ROOT / '.hf-cache/modules'))
    os.environ.setdefault('CUDA_CACHE_PATH', str(ROOT / '.cuda-cache'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true')
    os.environ.setdefault('RAYON_NUM_THREADS', '8')
    prepare_inputs(ROOT, args.output)
    if args.prepare_only:
        return
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    def stop(signum, frame):
        global STOP
        STOP = True
        print('Interrupción solicitada; guardando el chunk actual para reanudar.', flush=True)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    corpus = PostCorpus(args.output / 'inputs')
    try:
        for name in args.models:
            if STOP:
                break
            manifest = extract(name, corpus, args.output / name, args.model_root,
                               chunk_size=args.chunk_size, token_budget=args.token_budget,
                               max_batch_size=args.max_batch_size)
            if manifest['complete']:
                print(f'{name}: COMPLETO {manifest["shape"]}, FP16', flush=True)
    finally:
        corpus.close()


if __name__ == '__main__':
    main()
