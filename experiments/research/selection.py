"""Label-free selectors over existing per-post memmaps; only item texts are encoded."""
import hashlib
import json
from pathlib import Path

import numpy as np

from bigfive.post_embeddings import PostCorpus,CudaEncoder,SPECS
from bigfive.mil import atomic_numpy
from experiments.autonomy.run import atomic
from experiments.research.protocol import ROOT,ProtocolViolation,file_hash,digest
from experiments.research.features import SELF_SELECT
from experiments.research.generation import Fragment


def encode_items(inventories,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    ordered=[(i.name,n+1,text) for i in inventories for n,text in enumerate(i.items)]
    signature={'encoder':SPECS['mpnet'],'items':ordered}
    if (directory/'manifest.json').exists():
        saved=json.loads((directory/'manifest.json').read_text())
        if saved['signature_sha256']!=digest(signature):raise ProtocolViolation('Item cache incompatible')
        if saved['vectors_sha256']!=file_hash(directory/'vectors.npy'):raise ProtocolViolation('Item vectors corrupted')
        return np.load(directory/'vectors.npy'),ordered
    if len(ordered)>170:raise ProtocolViolation('Preregistered item inference cap exceeded')
    encoder=CudaEncoder('mpnet',ROOT/'data/models/post_embeddings',max_batch_size=16)
    records,lengths=encoder.tokenize([row[2] for row in ordered]);vectors=encoder.encode(records)
    if (lengths>SPECS['mpnet']['max_length']).any():raise ProtocolViolation('Question text truncated')
    atomic_numpy(directory/'vectors.npy',vectors)
    atomic(directory/'manifest.json',{'complete':True,'signature_sha256':digest(signature),
        'items':len(ordered),'post_encoder_calls':0,'item_encoder_calls':len(ordered),
        'vectors_sha256':file_hash(directory/'vectors.npy'),'encoder_files':encoder.files})
    return vectors,ordered


def round_robin(rankings,limit):
    result=[];seen=set();position=0
    while len(result)<limit:
        advanced=False
        for ranking in rankings:
            while position<len(ranking):
                value=int(ranking[position])
                if value not in seen:
                    seen.add(value);result.append(value);advanced=True
                    break
                break
            if len(result)==limit:break
        if not advanced and position>=max((len(r) for r in rankings),default=0):break
        position+=1
    return np.asarray(result,dtype=np.int64)


class PostSelector:
    def __init__(self,bag_store):
        self.bags=bag_store;self.corpus=PostCorpus(ROOT/'data/features_v3/post_embeddings/inputs')

    def select(self,author,method,k,queries=None,query_domains=None):
        rows=self.bags.rows(author)
        if method=='R0':return rows.copy()
        if method not in ('R1','R2','R3') or k not in (32,128):raise ProtocolViolation('Selector outside frozen family')
        ids=self.bags.index['source_post_id'][rows]
        if not len(rows):return rows
        priorities=np.asarray([int.from_bytes(hashlib.sha256(f'20261125:{int(x)}'.encode()).digest()[:8],'big') for x in ids],dtype=np.uint64)
        if method=='R1':return rows[np.argsort(priorities,kind='stable')[:k]]
        if method=='R2':
            texts=self.corpus.texts(rows)
            score=np.asarray([len(SELF_SELECT.findall(t)) for t in texts])
            return rows[np.lexsort((ids,priorities,-score))[:k]]
        if queries is None or query_domains is None:raise ProtocolViolation('R3 needs signed item queries and fixed domain keys')
        queries=np.asarray(queries,dtype=np.float32);domains=np.asarray(query_domains)
        if queries.shape[0]!=len(domains) or queries.shape[1]!=self.bags.dimension:raise ProtocolViolation('Item/post embedding dimension mismatch')
        scores=np.empty((len(rows),5),dtype=np.float32)
        for start in range(0,len(rows),4096):
            similarity=np.asarray(self.bags.X[rows[start:start+4096]],np.float32)@queries.T
            for trait in range(5):
                if not (domains==trait).any():raise ProtocolViolation('Retrieval questionnaire lacks a domain')
                scores[start:start+len(similarity),trait]=similarity[:,domains==trait].max(1)
        rankings=[rows[np.lexsort((ids,-scores[:,j]))] for j in range(5)]
        return round_robin(rankings,min(k,len(rows)))

    def fragments(self,author,rows,tokenizer,*,post_token_cap=2048):
        if np.any(self.bags.index['author_index'][rows]!=author):raise ProtocolViolation('Cross-author post selection')
        remaining=post_token_cap;result=[]
        author_id='author-'+hashlib.sha256(self.bags.authors[author]['username'].encode()).hexdigest()[:16]
        for row,body in zip(rows,self.corpus.texts(rows)):
            if remaining<=0:break
            # Prefix characters remain exact; token decoding could normalize text/offsets.
            low,high=0,len(body)
            while low<high:
                mid=(low+high+1)//2
                if len(tokenizer.encode(body[:mid],add_special_tokens=False))<=remaining:low=mid
                else:high=mid-1
            text=body[:low]
            if not text:continue
            remaining-=len(tokenizer.encode(text,add_special_tokens=False))
            result.append(Fragment.from_body(author_id,int(self.bags.index[row]['source_post_id']),body,end=low))
        return result

    def close(self):self.corpus.close()


def selected_moments(bags,rows_by_author):
    means=np.zeros((len(rows_by_author),bags.dimension));seconds=np.zeros_like(means);counts=[]
    for author,rows in enumerate(rows_by_author):
        rows=np.asarray(rows,dtype=np.int64)
        if len(np.unique(rows))!=len(rows) or np.any(bags.index['author_index'][rows]!=author):
            raise ProtocolViolation('Duplicate or foreign-author selected rows')
        values=np.asarray(bags.X[rows],np.float64)
        if len(rows):means[author]=values.mean(0);seconds[author]=(values*values).mean(0)
        counts.append(len(rows))
    return means,seconds,np.asarray(counts)
