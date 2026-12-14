"""Materialize exact accepted retrieval features once, without label access.

No selection, encoder, predictive fitting or scheduler is introduced. Existing
accepted rows, original selected_moments and exact document concatenation feed
the existing CountDocumentView cache. Vocabulary pruning and IDF stay fit-local.
"""
import argparse
import csv
import gc
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch

from bigfive.mil import BagStore, atomic_numpy
from bigfive.post_embeddings import PostCorpus
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.auxiliary import DocumentView
from experiments.research.features import statistical_pooling
from experiments.research.jobs.count_documents import CountDocumentView
from experiments.research.methods import tabular, ridge_candidates
from experiments.research.protocol import (ROOT, Budget, ProtocolViolation,
    file_hash, digest)
from experiments.research.selection import selected_moments
from experiments.research.verify import remaining


KEYS=tuple(f'{method}-{k}' for method in ('R1','R2','R3') for k in (32,128))


def accepted_selections(study):
    origin=Path(study)/'retrieval_independent_v9_certificate'
    accepted=json.loads((origin/'state.json').read_text()).get('done',{}).get('independent-retrieval')
    path=origin/'retrieval.json';proof=json.loads(path.read_text())
    if not accepted or accepted['evidence_sha256']!=file_hash(path) or not proof['complete']:
        raise ProtocolViolation('Original complete retrieval study must be native accepted')
    if set(proof['selections'])!=set(KEYS) or proof['post_embeddings_regenerated']:
        raise ProtocolViolation('Original six label-free selections changed')
    frozen=json.loads((origin/'manifest.json').read_text())['protected']
    critical={name:file_hash(ROOT/name) for name in ('bigfive/features.py','bigfive/models.py',
        'experiments/research/selection.py','experiments/research/auxiliary.py',
        'experiments/research/tabular.py','pyproject.toml','uv.lock')}
    if any(frozen.get(str(ROOT/name))!=sha for name,sha in critical.items()):
        raise ProtocolViolation('Accepted retrieval numerical sources are not the current method')
    return origin,proof,dict(run=str(origin),evidence='retrieval.json',sha256=file_hash(path),
        original_critical_sources=critical)


def checked_rows(selection,bag):
    if (selection['source']!=bag.source or selection['label_free'] is not True
            or len(selection['rows'])!=len(bag.authors)):
        raise ProtocolViolation('Retrieval source or original author roster differs')
    limit=selection['maximum_posts'];rows=[]
    for author,raw in enumerate(selection['rows']):
        selected=np.asarray(raw,dtype=np.int64)
        if (len(selected)!=min(limit,int(bag.counts[author]))
                or len(np.unique(selected))!=len(selected)
                or np.any(selected<0) or np.any(selected>=len(bag.index))
                or np.any(bag.index['author_index'][selected]!=author)):
            raise ProtocolViolation('Selected post bounds, count, uniqueness or owner changed')
        rows.append(selected)
    return rows


def exact_grams(reference,cached,fit,valid):
    if reference.signature!=cached.signature:
        raise ProtocolViolation('Unfiltered count cache changed the original document identity')
    A,B,p=reference.fold_features(fit,valid);C,D,q=cached.fold_features(fit,valid)
    if p!=q or not np.array_equal((A@A.T).toarray(),(C@C.T).toarray()) or not np.array_equal((B@A.T).toarray(),(D@C.T).toarray()):
        raise ProtocolViolation('Original train-only vocabulary/IDF or numerical Gram order differs')
    return dict(train_authors=len(fit),validation_authors=len(valid),
        original_training_Gram_bitexact=True,original_validation_Gram_bitexact=True,
        original_fit_only_vocabulary_and_IDF_bitexact=True)


def prepare(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    study=output.parent;budget=Budget(study,phase='P07')
    with budget.measured('cpu'):
        tested=subprocess.run([sys.executable,'-m','unittest',
            'experiments.research.diagnostics.test_retrieval_features','-v'],
            cwd=ROOT,capture_output=True,text=True,timeout=300)
        log=output/'actual_feature_tests.log';log.write_text(tested.stdout+tested.stderr)
        count=re.search(r'Ran (\d+) tests? in',tested.stderr)
        if tested.returncode or not count or int(count[1])!=2 or 'skipped=' in tested.stderr:
            raise ProtocolViolation('Actual count-cache fit isolation and ownership tests failed')
        origin,prior,dependency=accepted_selections(study)
        inputs=ROOT/'data/features_v3/post_embeddings/inputs'
        manifest=json.loads((inputs/'manifest.json').read_text())
        for name,record in manifest['files'].items():
            if file_hash(inputs/name)!=record['sha256']:
                raise ProtocolViolation('Original embedding-input text/index metadata changed')
        bags={encoder:BagStore(ROOT/'data/features_v3/post_embeddings',encoder,
            ROOT/'experiments/results/semantic_mil_v1/author_moments'/encoder) for encoder in ('mpnet','luar')}
        if len(bags['mpnet'].authors)!=1611 or bags['mpnet'].authors!=bags['luar'].authors:
            raise ProtocolViolation('Original shared1611-author embedding roster changed')
        if not np.array_equal(bags['mpnet'].index,bags['luar'].index):
            raise ProtocolViolation('Semantic encoders have a different source post-row mapping')
        forbidden={'labels','agreeableness','openness','conscientiousness','extraversion','neuroticism'}
        if any(forbidden&set(row) for row in bags['mpnet'].authors):
            raise ProtocolViolation('Feature preparation must not receive target columns')
        with (ROOT/'data/features_v3/tfidf_full/folds.csv').open() as stream:
            assignment=list(csv.DictReader(stream))
        if len(assignment)!=1288 or [r['username'] for r in assignment]!=[a['username'] for a in bags['mpnet'].authors[:1288]]:
            raise ProtocolViolation('Original author-fold order differs')
        folds=np.asarray([int(r['fold']) for r in assignment]);fit=np.flatnonzero(folds!=0);valid=np.flatnonzero(folds==0)
        binding=dict(dependency=dependency,input_manifest_sha256=file_hash(inputs/'manifest.json'),
            inputs_actual_files_sha256={k:v['sha256'] for k,v in manifest['files'].items()},
            data_sources={name:bag.source for name,bag in bags.items()},
            items50_manifest_sha256=file_hash(study/'items50/manifest.json'),
            producer_source_sha256=file_hash(__file__),
            moment_function_source_sha256=file_hash(ROOT/'experiments/research/selection.py'),
            count_source_sha256=file_hash(ROOT/'experiments/research/jobs/count_documents.py'),
            original_document_source_sha256=file_hash(ROOT/'experiments/research/auxiliary.py'),
            folds_sha256=file_hash(ROOT/'data/features_v3/tfidf_full/folds.csv'))
        if (output/'features.json').exists():
            complete=json.loads((output/'features.json').read_text())
            if complete['binding']!=binding:raise ProtocolViolation('Prepared retrieval features have another source')
            return complete
        proof=dict(complete=False,scope='label_free_retrieval_feature_reuse_not_predictive_P07',binding=binding,
            actual_authors=1611,target_labels_read=False,test_labels_available=False,
            new_post_embeddings=0,new_item_embeddings=0,new_post_selections=0,
            learned_vocabulary_frequency_or_IDF_fitted_globally=False,
            actual_tests=dict(executed=2,failures=0,errors=0,skipped=0,
                log_sha256=file_hash(log),synthetic_only=True),views={})
        corpus=PostCorpus(inputs)
        try:
            for key in KEYS:
                descriptor=prior['selections'][key];selected=origin/descriptor['file']
                if file_hash(selected)!=descriptor['sha256']:
                    raise ProtocolViolation('Native accepted selected rows changed')
                selection=json.loads(selected.read_text());rows=checked_rows(selection,bags['mpnet'])
                folder=output/'views'/key;folder.mkdir(parents=True,exist_ok=True)
                documents=[' \n '.join(corpus.texts(r)) for r in rows]
                atomic(folder/'documents.json',documents)
                view=dict(selection_sha256=file_hash(selected),files={'documents.json':file_hash(folder/'documents.json')},
                    documents_content_sha256=digest(documents),semantic_components={},text_Grams={})
                for encoder,bag in bags.items():
                    mean,second,counts=selected_moments(bag,rows)
                    for kind,value in (('means',mean),('seconds',second),('counts',counts)):
                        filename=encoder+'-'+kind+'.npy';atomic_numpy(folder/filename,value);view['files'][filename]=file_hash(folder/filename)
                    blocks=statistical_pooling(mean,second,counts)
                    name=key+'-'+encoder
                    procedure=tabular(blocks,ridge_candidates(key,['S2']),None,counts==0)
                    receipts=json.loads((origin/prior['experiments'][name]['directory']/'fit_receipts.json').read_text())
                    if receipts['procedure']!=procedure.identity:
                        raise ProtocolViolation('Cached selected moments changed accepted primitive identity')
                    view['semantic_components'][encoder]=procedure.identity
                blocks={}
                for kind in ('words','chars'):
                    reference=DocumentView(documents,kind)
                    cached=CountDocumentView(documents,kind,folder/'counts'/kind)
                    view['text_Grams'][kind]=exact_grams(reference,cached,fit,valid)
                    view['files']['counts/'+kind+'/manifest.json']=file_hash(folder/'counts'/kind/'manifest.json')
                    blocks[kind]=cached
                procedure=tabular(blocks,ridge_candidates(key,['words','chars']),None,np.asarray([len(r)==0 for r in rows]))
                receipts=json.loads((origin/prior['experiments'][key+'-tfidf']['directory']/'fit_receipts.json').read_text())
                if receipts['procedure']!=procedure.identity:
                    raise ProtocolViolation('Cached document views changed accepted primitive identity')
                view['text_component_identity']=procedure.identity
                proof['views'][key]=view;atomic(output/'partial.json',proof)
                print(json.dumps(dict(prepared_view=key,semantic_components=2,text_views=2)),flush=True)
                del blocks,documents,reference,cached;gc.collect()
        finally:corpus.close()
        proof.update(complete=True,actual_author_selection_pairs_verified=1611*6,
            actual_semantic_components_compatible=12,actual_text_components_compatible=6,
            actual_original_fold0_reference_Gram_pairs_verified=12,
            reference_equivalence_scope='all12textviews_originalfold0_not_full_nested_predictive_evaluation')
        atomic(output/'features.json',proof)
    return proof


def verify(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    proof=json.loads((output/'features.json').read_text());origin,prior,dependency=accepted_selections(output.parent)
    if (not proof['complete'] or proof['binding']['dependency']!=dependency
            or set(proof['views'])!=set(KEYS) or proof['target_labels_read']):
        raise ProtocolViolation('Prepared retrieval roster/source incomplete or changed')
    if proof['actual_tests']['log_sha256']!=file_hash(output/'actual_feature_tests.log'):
        raise ProtocolViolation('Actual source-ownership/fit-isolation test log changed')
    with Budget(output.parent,phase='P07').measured('cpu'):
        for key,view in proof['views'].items():
            folder=output/'views'/key
            if view['selection_sha256']!=file_hash(origin/prior['selections'][key]['file']):
                raise ProtocolViolation('Original selected rows changed')
            for name,sha in view['files'].items():
                if file_hash(folder/name)!=sha:raise ProtocolViolation('Prepared retrieval artifact changed')
            documents=json.loads((folder/'documents.json').read_text())
            if len(documents)!=1611 or digest(documents)!=view['documents_content_sha256']:
                raise ProtocolViolation('Prepared selected documents changed author order/content')
            for kind in ('words','chars'):
                # Constructor checks all unfiltered counts/first-position files.
                CountDocumentView(documents,kind,folder/'counts'/kind)
            for encoder in ('mpnet','luar'):
                mean=np.load(folder/(encoder+'-means.npy'));second=np.load(folder/(encoder+'-seconds.npy'));counts=np.load(folder/(encoder+'-counts.npy'))
                if mean.shape!=second.shape or len(mean)!=1611 or len(counts)!=1611 or not np.isfinite(mean).all() or not np.isfinite(second).all():
                    raise ProtocolViolation('Prepared selected moments invalid')
    if torch.cuda.is_initialized():raise ProtocolViolation('CPU retrieval feature preparation initialized CUDA')
    proof['actual_verification_summary']=dict(all6selection_and_document_hashes_verified=True,
        actual1611_author_rows_per_view=True,actual_semantic_components=12,actual_text_components=6,
        actual_count_and_first_position_stores=12,cuda_initialized=False,
        new_predictive_models=0,full_P07_hybrid_still_required=True,
        actual_original_fold0_reference_Gram_pairs=12)
    atomic(output/'features.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','verify']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=(prepare if args.action=='prepare' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'],views=len(value['views']))))
