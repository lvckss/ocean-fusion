"""Independent embedding checks and descriptive attention diagnostics."""

import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from bigfive.corpus import TRAITS
from bigfive.mil import attention_statistics, distribution_similarity
from bigfive.post_embeddings import SPECS, PostCorpus, atomic_json, fingerprint


def atomic_csv(path, frame):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, newline='') as stream:
        temporary = Path(stream.name)
        frame.to_csv(stream, index=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary,path)


def atomic_npz(path, **values):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        temporary=Path(stream.name); np.savez_compressed(stream,**values)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary,path)


def validate_embeddings(root, embeddings, authors, destination):
    """All rows, all IDs, all authors, original text, splits and file hashes."""
    root, embeddings = Path(root), Path(embeddings)
    manifest = json.loads((embeddings / 'inputs/manifest.json').read_text())
    if not manifest['complete']:
        raise ValueError('Input cache is incomplete')
    source_hashes = {}
    for source in manifest['signature']['sources']:
        actual = fingerprint(source['path'])
        if actual['sha256'] != source['sha256']:
            raise ValueError(f'Original corpus/splits changed: {source["path"]}')
        source_hashes[source['path']] = actual['sha256']
    for name, info in manifest['files'].items():
        if fingerprint(embeddings / 'inputs' / name)['sha256'] != info['sha256']:
            raise ValueError(f'Input index/text cache corrupted: {name}')
    processed = json.loads((root / 'data/processed_v3/manifest.json').read_text())
    posts_path = root / 'data/processed_v3/posts_clean.csv'
    if not processed['complete'] or fingerprint(posts_path)['sha256'] != processed['output_hashes']['posts_clean.csv']:
        raise ValueError('Current corpus is not the frozen corrected v3 corpus')
    with (embeddings / 'inputs/authors.csv').open() as stream:
        table = list(csv.DictReader(stream))
    if len(table) != len(authors):
        raise ValueError('Author count mismatch')
    for i,(cached,original) in enumerate(zip(table,authors)):
        if (cached['username'],cached['split'],int(cached['author_index']),int(cached['source_author_row'])) != (
                original['username'],original['source_split'],i,original['source_author_row']):
            raise ValueError(f'Author identity/split mismatch at row {i}')
    expected_counts = np.asarray([int(row['clean_posts']) for row in table])
    summary = pd.read_csv(root / 'data/processed_v3/authors_summary.csv').set_index('username')
    np.testing.assert_array_equal(expected_counts,[int(summary.loc[a['username'],'clean_posts']) for a in authors])
    corpus = PostCorpus(embeddings / 'inputs')
    n = manifest['posts']; counts = np.zeros(len(table),dtype=np.int64)
    lookup = {a['username']:i for i,a in enumerate(authors)}
    csv.field_size_limit(10**8)
    try:
        with posts_path.open(newline='') as stream:
            seen = 0
            for i,row in enumerate(csv.DictReader(stream)):
                author = lookup[row['username']]
                cached = corpus.index[i]
                if (int(cached['source_post_id']),int(cached['author_index']),int(cached['author_post_index'])) != (
                        int(row['source_post_id']),author,int(counts[author])):
                    raise ValueError(f'Post identity/order mismatch: {i}')
                if corpus.bodies[int(corpus.offsets[i]):int(corpus.offsets[i+1])] != row['body'].encode('utf-8'):
                    raise ValueError(f'Post text mismatch: {i}')
                counts[author] += 1; seen += 1
            if seen != n:
                raise ValueError('Post coverage mismatch')
        np.testing.assert_array_equal(counts,expected_counts)
    finally:
        corpus.close()
    proof = {'complete':True,'posts':n,'authors':len(table),'all_post_ids_and_bodies_verified':True,
             'all_author_ids_splits_and_counts_verified':True,'source_hashes':source_hashes,
             'inputs_manifest':fingerprint(embeddings / 'inputs/manifest.json'),'models':{}}
    for name,spec in SPECS.items():
        folder = embeddings / name
        record = json.loads((folder / 'manifest.json').read_text())
        if not record['complete'] or record['completed_posts'] != n or record['signature']['model'] != spec:
            raise ValueError(f'Incomplete/wrong encoder: {name}')
        if record['signature']['inputs_manifest_sha256'] != proof['inputs_manifest']['sha256']:
            raise ValueError(f'Encoder uses another post index: {name}')
        X = np.load(folder / 'embeddings.npy',mmap_mode='r')
        done = np.load(folder / 'done.npy',mmap_mode='r')
        lengths = np.load(folder / 'raw_token_lengths.npy',mmap_mode='r')
        if X.shape != (n,spec['dimension']) or X.dtype != np.float16 or done.shape != (n,) or not done.all():
            raise ValueError(f'Invalid dimensions/dtype/completion: {name}')
        if lengths.shape != (n,) or not (lengths>0).all():
            raise ValueError(f'Invalid token coverage: {name}')
        error = 0.
        for start in range(0,n,32768):
            block = X[start:start+32768].astype(np.float32)
            if not np.isfinite(block).all():
                raise ValueError(f'Nonfinite embeddings: {name}/{start}')
            error = max(error,float(np.abs(np.linalg.norm(block,axis=1)-1).max()))
        if error >= .01:
            raise ValueError(f'Non-normalized embeddings: {name}')
        proof['models'][name] = {'shape':list(X.shape),'dtype':'float16','max_norm_error':error,
                                'manifest':fingerprint(folder / 'manifest.json'),
                                'embeddings':fingerprint(folder / 'embeddings.npy'),
                                'done':fingerprint(folder / 'done.npy'),
                                'raw_token_lengths':fingerprint(folder / 'raw_token_lengths.npy')}
        print(f'Validated {name}: {n:,} post vectors',flush=True)
    atomic_json(destination,proof)
    return proof


def stable_panel(data, ntrain, size):
    """Label-blind TEST text panel, descriptive only; never used by selection."""
    candidates = [i for i in range(ntrain,len(data.counts)) if data.counts[i]>1]
    key = lambda a: hashlib.sha256(data.authors[a]['username'].encode()).hexdigest()
    return np.asarray(sorted(candidates,key=key)[:size],dtype=np.int64)


class AttentionWriter:
    def __init__(self, data, directory, fold, kind, valid, anchors):
        self.data, self.directory, self.fold = data, Path(directory), fold
        self.directory.mkdir(parents=True,exist_ok=True)
        self.kind, self.valid, self.panel = kind,set(map(int,valid)),set(map(int,anchors))
        self.queries = 1 if kind=='shared' else 5
        path = self.directory / 'weights.npy'
        if path.exists():
            self.weights = np.load(path,mmap_mode='r+')
            if self.weights.shape != (len(data.X),self.queries):
                raise ValueError('Attention memmap dimensions changed')
        else:
            self.weights = np.lib.format.open_memmap(path,mode='w+',dtype='<f4',shape=(len(data.X),self.queries))
            self.weights[:] = np.nan; self.weights.flush()
        self.statistics, self.pairs, self.extremes, self.anchors = [],[],[],{}

    def add(self, author, rows, weights):
        if len(rows) and (not np.isfinite(weights).all() or not np.allclose(weights.sum(0),1,atol=2e-5)):
            raise ValueError('Invalid attention weights')
        if author in self.panel:
            self.anchors[author] = (rows.copy(),weights.copy())
        if author not in self.valid:
            return
        self.weights[rows] = weights
        base = {'author_row':author,'username':self.data.authors[author]['username'],'fold':self.fold}
        stats,pairs = attention_statistics(weights)
        for row in stats:
            row.update(base,trait='shared_all_traits' if self.queries==1 else TRAITS[row['query']])
            self.statistics.append(row)
        for row in pairs:
            row.update(base,posts=len(rows),trait_a=TRAITS[row['query_a']],trait_b=TRAITS[row['query_b']])
            self.pairs.append(row)
        for q in range(self.queries):
            order = np.argsort(weights[:,q],kind='stable')
            for direction, chosen in [('lowest',order[:3]),('highest',order[::-1][:3])]:
                for rank,local in enumerate(chosen,1):
                    self.extremes.append({**base,'trait':'shared_all_traits' if self.queries==1 else TRAITS[q],
                                          'side':direction,'rank':rank,'embedding_row':int(rows[local]),
                                          'source_post_id':int(self.data.index[rows[local]]['source_post_id']),
                                          'weight':float(weights[local,q]),
                                          'relative_to_uniform':float(weights[local,q]*len(rows))})

    def finish(self):
        self.weights.flush()
        for name,rows in [('statistics',self.statistics),('trait_pairs',self.pairs),('post_extremes',self.extremes)]:
            atomic_csv(self.directory / f'{name}_{self.fold}.csv',pd.DataFrame(rows))
        panel = sorted(self.anchors)
        counts = [len(self.anchors[a][0]) for a in panel]
        atomic_npz(self.directory / f'anchors_{self.fold}.npz',authors=np.asarray(panel),counts=np.asarray(counts),
                   post_rows=np.concatenate([self.anchors[a][0] for a in panel]) if panel else np.zeros(0,dtype=int),
                   weights=np.concatenate([self.anchors[a][1] for a in panel]) if panel else np.zeros((0,self.queries)))
        atomic_json(self.directory / f'complete_{self.fold}.json',{
            'complete':True,'fold':self.fold,'queries':self.queries,'evaluation_authors':len(self.valid),
            'panel_authors':panel,'panel_used_for_model_selection':False,
            'weights_train':'author outer-OOF','weights_test':'full-train refit',
            'all_publications_in_each_bag_used':True,'causal_interpretation':False})


def attention_stability(data, entry, ntrain):
    entry = Path(entry); rows = []
    first = np.load(entry / 'attention_seed0/weights.npy',mmap_mode='r')
    second = np.load(entry / 'attention_seed1/weights.npy',mmap_mode='r')
    for author in range(ntrain):
        post_rows = data.rows(author)
        if len(post_rows)<2:
            continue
        for q in range(first.shape[1]):
            rows.append({'comparison':'seeds_same_configuration','author_row':author,'query':q,
                         **distribution_similarity(first[post_rows,q],second[post_rows,q])})
    anchors = [np.load(entry / f'attention_seed0/anchors_{fold}.npz') for fold in range(5)]
    for a,b in itertools.combinations(range(5),2):
        A,B = anchors[a],anchors[b]
        np.testing.assert_array_equal(A['authors'],B['authors'])
        np.testing.assert_array_equal(A['post_rows'],B['post_rows'])
        offset = 0
        for author,count in zip(A['authors'],A['counts']):
            for q in range(first.shape[1]):
                rows.append({'comparison':'outer_folds_unlabeled_test_panel','author_row':int(author),
                             'fold_a':a,'fold_b':b,'query':q,
                             **distribution_similarity(A['weights'][offset:offset+count,q],B['weights'][offset:offset+count,q])})
            offset += count
    result = pd.DataFrame(rows)
    atomic_csv(entry / 'attention_stability.csv',result)
    for a in anchors:
        a.close()
    return result
