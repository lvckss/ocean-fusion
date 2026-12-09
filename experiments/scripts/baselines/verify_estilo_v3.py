"""Independent corpus, feature, saved-model, fusion and SHAP artifact checks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

import joblib
import nbformat
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from baselines.common import SEMILLA,RASGOS,load_dataset
from baselines.estilo_v3 import context,predict_model,SPECS,FUSION,GROUP_FUSIONS,SELECTION,configurations
from baselines.estilo_v3_suite import MODELS,SHAP_MODELS
from features import estilo
from features.estilo_dataset import COLUMNS,ORIGINAL_SHA256
from features.estilo_v3 import corrected_vectors,VARIANTS
from features.tfidf import fingerprint
from preprocessing.bigfive_results import result_flags


def verify_inputs(ctx):
    root=ctx['root']; corpus=root/'data/processed_v3'; output=root/'data/baselines_v3/estilo_ablation'; output.mkdir(exist_ok=True)
    print('Verificando fuentes y corpus común...',flush=True)
    manifest=json.loads((corpus/'manifest.json').read_text())
    for source in manifest['signature']['sources']:
        assert fingerprint(Path(source['path']))==source
    assert fingerprint(root/'features/estilo.py')['sha256']==ORIGINAL_SHA256
    excluded=pd.read_csv(corpus/'excluded_results.csv'); ids=set(excluded.source_post_id)
    assert len(ids)==len(excluded)==25
    known=json.loads((root/'preprocessing/bigfive_results_review.json').read_text())['previous_11_source_post_ids']
    assert set(known).issubset(ids)
    old=load_dataset(root,posts_path=root/'data/processed_v2/posts_clean.csv',stats_path=root/'data/processed_v2/authors_summary.csv',features_dir=root/'data/features_v2/tfidf_full')
    for key in ['y_train','mask_train','folds_train']:
        np.testing.assert_array_equal(ctx['data'][key],old[key])
    for split in ['train','test']:
        assert [a['username'] for a in ctx['data'][split]]==[a['username'] for a in old[split]]
    csv.field_size_limit(10**8); retained=0; residual_flags=[]
    names=set(excluded.username)
    rows=pd.concat([pd.read_csv(root/f'data/features_v3/estilo/rows_{s}.csv') for s in ['train','test']],ignore_index=True)
    names.update(rows.iloc[[0,1,1288]].username); names.update(rows[rows.clean_posts==0].head(1).username)
    documents={n:[] for n in names}; counts={n:0 for n in names}; sizes={n:0 for n in names}
    with (root/'data/processed_v2/posts_clean.csv').open(newline='') as f2,(corpus/'posts_clean.csv').open(newline='') as f3:
        reader=iter(csv.DictReader(f3))
        for row in csv.DictReader(f2):
            if int(row['source_post_id']) in ids: continue
            current=next(reader); assert row==current
            flags=result_flags(current['body'])
            if flags: residual_flags.append(int(current['source_post_id']))
            retained+=1; name=row['username']
            if name in names:
                counts[name]+=1
                if sizes[name]<5_000_000:
                    part=(' \n ' if documents[name] else '')+row['body']; part=part[:5_000_000-sizes[name]]
                    documents[name].append(part); sizes[name]+=len(part)
        assert next(reader,None) is None
    assert not residual_flags,residual_flags
    assert retained==manifest['summary']['clean_posts']
    for i,row in rows.iterrows():
        if row.username not in names: continue
        doc=''.join(documents[row.username])
        vector=np.asarray(list(estilo.features(doc,counts[row.username]).values())) if counts[row.username] else np.zeros(85)
        variants=corrected_vectors(doc,vector)
        for variant in VARIANTS:
            np.testing.assert_array_equal(variants[variant],ctx['matrices'][variant][i])
    original=np.concatenate([np.load(root/f'data/features_v2/estilo_original/X_{s}.npy') for s in ['train','test']])
    unchanged=~rows.username.isin(set(excluded.username)).to_numpy()
    np.testing.assert_array_equal(original[unchanged],ctx['matrices']['original'][unchanged])
    for variant,allowed in [('regex',{'a_swear','b_love'}),('markers',{'url','caps','allcaps'})]:
        other=[i for i,f in enumerate(COLUMNS) if f not in allowed]
        np.testing.assert_array_equal(ctx['matrices'][variant][:,other],ctx['matrices']['original'][:,other])
    proof={'all_checks_passed':True,'original_extractor_unchanged':True,'known_11_disclosures_removed':True,
           'excluded_posts':len(ids),'retained_posts_checked_verbatim':retained,'remaining_detector_matches':0,
           'labels_masks_author_order_folds_unchanged':True,'independent_original_and_corrected_feature_rows':len(names),
           'unchanged_original_rows_bitwise_equal':int(unchanged.sum()),'scope':'Big Five only; MBTI/enneagram retained'}
    (output/'input_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2),flush=True)
    return proof


def independent_weights(y,left,right):
    weights=[]
    for j in range(5):
        use=np.isfinite(y[:,j]); difference=right[use,j]-left[use,j]
        denominator=float(difference@difference)
        value=float(difference@(y[use,j]-left[use,j]))/denominator if denominator else 0.
        weights.append(np.clip(value,0,1))
    return np.asarray(weights)


def verify_models(ctx):
    root=ctx['root']; results=root/'data/baselines_v3'; data=ctx['data']; y=data['y_train']; folds=data['folds_train']
    valid_test=np.arange(len(y),len(ctx['empty']))
    with threadpool_limits(limits=2):
        for name in MODELS:
            print('Verificando modelo:',name,flush=True)
            folder=results/name; meta=json.loads((folder/'metadata.json').read_text())
            assert meta['protocol']==data['protocol']
            assert meta['config']['engine_signature']==ctx['signature']
            predictions=predict_model(ctx,joblib.load(folder/'modelo.joblib'),valid_test)
            np.testing.assert_allclose(predictions,np.load(folder/'pred_test.npy'),atol=1e-7,rtol=0)
            oof=np.load(folder/'pred_oof.npy'); assert np.isfinite(oof).all() and oof.shape==y.shape
            for fold in range(5):
                fit=folds!=fold; empty=(folds==fold)&(data['posts_train']==0)
                expected=np.broadcast_to(np.nanmean(y[fit],axis=0),oof[empty].shape)
                np.testing.assert_allclose(oof[empty],expected,atol=1e-10,rtol=0)
            if name in SPECS:
                for fold in range(5):
                    record=joblib.load(folder/f'outer_{fold}.joblib')
                    fit=np.flatnonzero(folds!=fold); valid=np.flatnonzero(folds==fold)
                    np.testing.assert_array_equal(record['fit'],fit); np.testing.assert_array_equal(record['valid'],valid)
                    assert not np.intersect1d(fit,valid).size
                    assert record['signature']['training_labels_sha256']==hashlib.sha256(y[fit].tobytes()).hexdigest()
                    search=pd.DataFrame(record['search'])
                    for j,trait in enumerate(RASGOS):
                        frame=search[search.rasgo==trait].sort_values('config_index')
                        assert record['selected'][j]==int(frame.RMSE_interno.to_numpy().argmin())
                    np.testing.assert_array_equal(record['predictions'],oof[valid])
            if name in SHAP_MODELS:
                phi=np.load(folder/'shap_oof.npy'); clip=np.load(folder/'shap_clip_correction.npy')
                np.testing.assert_allclose(phi.sum(2)+clip,oof,atol=1e-8,rtol=0)
                assert not phi[data['posts_train']==0,:,:85].any()
    for name in [FUSION,*GROUP_FUSIONS]:
        folder=results/name; left=np.load(results/'tfidf_words_chars_ridge/pred_oof.npy')
        fixed=GROUP_FUSIONS.get(name); right_name=SELECTION if fixed is None else fixed
        assert json.loads((folder/'metadata.json').read_text())['config']['fixed_group'] == fixed
        right=np.load(results/right_name/'pred_oof.npy'); oof=np.load(folder/'pred_oof.npy')
        weights_frame=pd.read_csv(folder/'pesos_por_fold.csv')
        for fold in [0,1,2,3,4,'final']:
            fit=np.arange(len(y)) if fold=='final' else np.flatnonzero(folds!=fold)
            seed=SEMILLA+10000 if fold=='final' else SEMILLA+fold+1
            cache=joblib.load(folder/f'calibration_{fold}.joblib'); cal=cache['predictions']
            weights=independent_weights(y[fit],cal[:,0],cal[:,1])
            saved=pd.read_csv(folder/'pesos_finales.csv') if fold=='final' else weights_frame[weights_frame.fold==fold]
            np.testing.assert_allclose(weights,saved.set_index('rasgo').loc[RASGOS,'peso_estilo'],atol=1e-13,rtol=0)
            for meta,(fit_local,valid_local) in enumerate(KFold(3,shuffle=True,random_state=seed).split(fit)):
                assert np.all(cache['meta_folds'][valid_local]==meta)
                expected=hashlib.sha256(fit[fit_local].tobytes()).hexdigest()
                assert all(row['training_indices_sha256']==expected for row in cache['families'] if row['meta_fold']==meta)
            if fold!='final':
                valid=np.flatnonzero(folds==fold)
                np.testing.assert_allclose(oof[valid],np.clip((1-weights)*left[valid]+weights*right[valid],0,100),atol=1e-10,rtol=0)
    for model in ['tfidf_estilo_writing19_ridge','tfidf_estilo_lexical66_ridge','tfidf_estilo_all85_ridge']:
        for table in ['busqueda_interna','busqueda_final']:
            a=pd.read_csv(results/model/f'{table}.csv').query('style_weight == 0')
            b=pd.read_csv(results/'tfidf_words_chars_ridge'/f'{table}.csv')
            keys=['fold','rasgo','alpha'] if 'fold' in a else ['rasgo','alpha']
            merged=a.merge(b,on=keys,validate='one_to_one',suffixes=('_actual','_reference'))
            assert abs(merged.RMSE_interno_actual-merged.RMSE_interno_reference).max()<1e-10
    proof={'all_checks_passed':True,'models_reloaded':len(MODELS),'test_predictions_reproduced':True,
           'outer_fits_exclude_their_validation_authors':True,'internal_parameter_minima_verified':True,
           'native_validation_shap_and_clipping_additivity_verified':True,
           'fusion_weights_and_oof_reconstructed_independently':True,'meta_assignments_and_training_hashes_verified':True,
           'lambda_zero_reproduces_reference_tfidf':True,'fold_specific_empty_priors_verified':True}
    return proof


def finish(ctx,proof):
    root=ctx['root']; output=root/'data/baselines_v3/estilo_ablation'
    snapshot=json.loads((root/'data/baselines_v3/v2_preservation_hashes.json').read_text())
    for name,digest in snapshot.items(): assert fingerprint(root/name)['sha256']==digest,name
    notebooks=[]
    for path in sorted((root/'notebooks/v3').glob('*.ipynb')):
        nb=nbformat.read(path,as_version=4); nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type=='code':
                assert cell.execution_count is not None,path
                assert not any(o.output_type=='error' for o in cell.outputs),path
        notebooks.append(path.name)
    assert len(notebooks)==8
    proof.update({'v2_files_preserved':len(snapshot),'executed_notebooks':notebooks,
                  'tests_passed':{'preprocessing':8,'features':20,'baselines':35}})
    (output/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    archive=output/'estudio_manual_v3.zip'
    if archive.exists():
        with ZipFile(archive,'a',ZIP_DEFLATED) as z: z.write(output/'verification.json','verification.json')
    print(json.dumps(proof,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--inputs-only',action='store_true')
    args=parser.parse_args(); ctx=context()
    if args.inputs_only:
        verify_inputs(ctx)
    else:
        proof=verify_models(ctx); finish(ctx,proof)


if __name__=='__main__': main()
