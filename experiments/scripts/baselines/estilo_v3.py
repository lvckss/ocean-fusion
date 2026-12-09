"""Frozen-protocol manual-feature experiments on the common corrected v3 corpus.

The numerical fit routine is copied from the frozen v2 engine, whose source and
artifacts stay unchanged. Routing, checkpointed outer models, SHAP, subgroup
ablations and heuristic variants are implemented explicitly for v3.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from scipy import linalg, sparse
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from baselines.common import RASGOS, SEMILLA, load_dataset, result_tables, rmse_by_trait, save_results
from baselines.estilo_experiment import configurations, stable_hash, STYLE_WEIGHTS
from baselines.late_fusion import ALPHAS, base_grams, base_predict, convex_weights, fuse_predictions, inner_grid, run_single as run_lexical
from baselines.lexical import ridge_grid, combine_feature_blocks, predict_ridge
from features.estilo_dataset import COLUMNS, GROUPS as ORIGINAL_GROUPS
from features.estilo_v3 import VARIANTS
from features.tfidf import fingerprint

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {**ORIGINAL_GROUPS, 'all76_no_mbti': [c for c in COLUMNS if c != 'a_mbti' and not c.startswith('b_mb_')]}
SPECS = {
    'estilo_writing19_ridge': {'group':'writing19','algorithm':'ridge'},
    'estilo_lexical66_ridge': {'group':'lexical66','algorithm':'ridge'},
    'estilo_all85_ridge': {'group':'all85','algorithm':'ridge'},
    'estilo_all85_catboost': {'group':'all85','algorithm':'catboost'},
    'estilo_all85_svr_rbf': {'group':'all85','algorithm':'svr'},
    'tfidf_estilo_writing19_ridge': {'group':'writing19','algorithm':'hybrid'},
    'tfidf_estilo_lexical66_ridge': {'group':'lexical66','algorithm':'hybrid'},
    'tfidf_estilo_all85_ridge': {'group':'all85','algorithm':'hybrid'},
    'estilo_volume2_ridge': {'group':'volume2','algorithm':'ridge'},
    'estilo_writing17_ridge': {'group':'writing17','algorithm':'ridge'},
    'estilo_lexical57_no_mbti_ridge': {'group':'lexical57_no_mbti','algorithm':'ridge'},
    'estilo_all85_markers_control_ridge': {'group':'all85','algorithm':'ridge','variant':'markers'},
    'estilo_writing19_catboost': {'group':'writing19','algorithm':'catboost'},
    'estilo_lexical66_catboost': {'group':'lexical66','algorithm':'catboost'},
    'estilo_all76_no_mbti_catboost': {'group':'all76_no_mbti','algorithm':'catboost'},
    'estilo_lexical57_no_mbti_catboost': {'group':'lexical57_no_mbti','algorithm':'catboost'},
    **{f'estilo_{v}85_catboost': {'group':'all85','algorithm':'catboost','variant':v} for v in ['markers','regex','tokenization','combined']},
}
FAMILIES = list(SPECS)[:5]  # exact v2 family-selection protocol for corpus reproduction
SELECTION = 'estilo_selected_nested'
FUSION = 'late_fusion_tfidf_estilo'
GROUP_FUSIONS = {
    'late_fusion_tfidf_writing19': 'estilo_writing19_catboost',
    'late_fusion_tfidf_lexical66': 'estilo_lexical66_catboost',
    'late_fusion_tfidf_no_mbti76': 'estilo_all76_no_mbti_catboost',
    'late_fusion_tfidf_no_mbti57': 'estilo_lexical57_no_mbti_catboost',
    'late_fusion_tfidf_corrected85': 'estilo_combined85_catboost',
}
TFIDF_MODELS = ['tfidf_words_ridge','tfidf_chars_ridge','tfidf_words_chars_ridge']
MODELS = ['media',*TFIDF_MODELS,*SPECS,SELECTION,FUSION,*GROUP_FUSIONS]


def context(root=ROOT):
    root=Path(root); directory=root/'data/features_v3/estilo'
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest['complete']
    for name,digest in manifest['output_hashes'].items():
        assert fingerprint(directory/name)['sha256']==digest
    data=load_dataset(root,posts_path=root/'data/processed_v3/posts_clean.csv',stats_path=root/'data/processed_v3/authors_summary.csv',features_dir=root/'data/features_v3/tfidf_full')
    matrices={v:np.concatenate([np.load(directory/f'X_{v}_{s}.npy') for s in ['train','test']]) for v in VARIANTS}
    empty=np.r_[data['posts_train'],data['posts_test']]==0
    for X in matrices.values():
        assert X.shape==(len(empty),85) and np.isfinite(X).all() and not X[empty].any()
    for split in ['train','test']:
        frame=pd.read_csv(directory/f'rows_{split}.csv')
        assert frame.username.tolist()==[a['username'] for a in data[split]]
        np.testing.assert_array_equal(frame.clean_posts,data[f'posts_{split}'])
    source=fingerprint(directory/'manifest.json')
    return {'root':root,'data':data,'matrices':matrices,'empty':empty,'feature_source':source,
            'cache':root/'data/features_v3/estilo_cv_cache','lexical':None,
            'signature':{'engine':fingerprint(Path(__file__)),'v2_numerical_engine':fingerprint(root/'baselines/estilo_experiment.py'),
                         'feature_source':source,'groups':GROUPS,'specs':SPECS,
                         'versions':{p:version(p) for p in ['numpy','scipy','scikit-learn','catboost']}}}


def lexical_base(ctx):
    if ctx['lexical'] is None:
        directory=ctx['root']/'data/features_v3'; counts={}; contexts={}
        full=json.loads((directory/'tfidf_full/manifest.json').read_text())
        for kind,name in [('words','raw_word_counts'),('chars','raw_char_counts')]:
            counts[kind]=sparse.load_npz(directory/name/'counts_train.npz')
            contexts[kind]=json.loads((directory/name/'metadata.json').read_text())['signature']
            assert contexts[kind]['sources']==full['sources']
        ctx['lexical']={'kind':'lexical','counts':counts,'contexts':contexts,'weights':{'words':.5,'chars':.5},
                        'cache_dir':directory/'tfidf_gram_cache','cv_cache':directory/'ridge_cv_predictions'}
    return ctx['lexical']


def lexical_grams(ctx,fit,valid):
    n=len(ctx['data']['train'])
    if np.max(valid,initial=-1)<n:
        K,V,_=base_grams(lexical_base(ctx),fit,valid)
        return K,V
    assert np.array_equal(fit,np.arange(n)) and np.all(valid>=n)
    path=ctx['cache']/f'final_lexical_grams_{stable_hash(valid.tolist())}.npz'
    if path.exists():
        with np.load(path) as z:
            assert z['source'].item()==stable_hash(ctx['feature_source'])
            return z['K'],z['V']
    K=np.zeros((n,n)); V=np.zeros((len(valid),n)); directory=ctx['data']['features_dir']
    for kind in ['words','chars']:
        X=sparse.load_npz(directory/kind/'X_train.npz').astype(np.float64)
        T=sparse.load_npz(directory/kind/'X_test.npz').astype(np.float64)[valid-n]
        K+=.5*(X@X.T).toarray(); V+=.5*(T@X.T).toarray()
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,source=stable_hash(ctx['feature_source']),K=K,V=V)
    return K,V


def matrix(ctx,spec):
    return ctx['matrices'][spec.get('variant','original')]


def scaled_group(ctx,spec,fit,valid):
    ids=[COLUMNS.index(c) for c in GROUPS[spec['group']]]; X=matrix(ctx,spec)[:,ids]
    scaler=StandardScaler().fit(X[fit]); dimension=max(int(np.count_nonzero(scaler.var_>0)),1)
    return scaler.transform(X[fit]),scaler.transform(X[valid]),scaler,dimension


def _fit_predict(ctx, name, y, fit, valid, selected=None, return_model=False):
    """All learned preprocessing sees fit authors only; labels use trait masks."""
    spec, fit, valid = SPECS[name], np.asarray(fit), np.asarray(valid)
    configs = configurations(spec)
    choices = [list(range(len(configs))) for _ in RASGOS] if selected is None else [[int(s)] for s in selected]
    output = np.full((len(valid), 5, len(configs) if selected is None else 1), np.nan)
    A, B, scaler, dimension = scaled_group(ctx, spec, fit, valid)
    prior = np.nanmean(y[fit], axis=0)
    models = []
    if spec['algorithm'] == 'hybrid':
        Klex, Vlex = lexical_grams(ctx, fit, valid)
        Ad, Bd = A / np.sqrt(dimension), B / np.sqrt(dimension)
        Kstyle, Vstyle = Ad @ Ad.T, Bd @ Ad.T
        for weight in STYLE_WEIGHTS:
            used = sorted({i for c in choices for i in c if configs[i]['style_weight'] == weight})
            if not used:
                continue
            alphas = sorted({configs[i]['alpha'] for i in used})
            values, solutions = ridge_grid((1-weight)*Klex+weight*Kstyle,
                                           (1-weight)*Vlex+weight*Vstyle,
                                           y[fit], ctx['empty'][valid] | ((weight == 0) & (np.count_nonzero(Vlex, axis=1) == 0)), alphas, return_solutions=return_model)
            for j in range(5):
                for i in choices[j]:
                    config = configs[i]
                    if config['style_weight'] == weight:
                        a = alphas.index(config['alpha'])
                        output[:, j, i if selected is None else 0] = values[:, j, a]
                        if return_model:
                            solution = solutions[j]
                            models.append((j, {'config': config, 'observed_global': fit[solution['observed']],
                                               'dual': solution['dual'][:, a], 'prior': solution['prior'],
                                               'column_mean': solution['column_mean']}))
    else:
        for j in range(5):
            observed = np.isfinite(y[fit, j])
            target = y[fit[observed], j]
            if spec['algorithm'] == 'ridge':
                mean = A[observed].mean(0)
                centered = A[observed] - mean
                eigenvalues, vectors = linalg.eigh(centered.T @ centered, check_finite=False)
                projected = vectors.T @ centered.T @ (target-target.mean())
                for i in choices[j]:
                    coef = vectors @ (projected / (np.maximum(eigenvalues, 0)+configs[i]['alpha']))
                    output[:, j, i if selected is None else 0] = (B-mean) @ coef + target.mean()
                    if return_model:
                        models.append((j, {'coef': coef, 'intercept': float(target.mean()-mean @ coef), 'config': configs[i]}))
            else:
                if spec['algorithm'] == 'catboost':
                    from catboost import CatBoostRegressor
                    indices = [COLUMNS.index(c) for c in GROUPS[spec['group']]]
                    train_X, valid_X = matrix(ctx, spec)[fit][:, indices], matrix(ctx, spec)[valid][:, indices]
                else:
                    train_X, valid_X = A, B
                for i in choices[j]:
                    config = configs[i]
                    if spec['algorithm'] == 'catboost':
                        model = CatBoostRegressor(**config, loss_function='RMSE', random_seed=SEMILLA+j,
                                                  task_type='CPU', thread_count=2, verbose=False,
                                                  allow_writing_files=False, bootstrap_type='No')
                    else:
                        model = SVR(C=config['C'], epsilon=config['epsilon'], kernel='rbf',
                                    gamma=config['gamma_multiplier']/dimension, cache_size=256)
                    model.fit(train_X[observed], target)
                    output[:, j, i if selected is None else 0] = model.predict(valid_X)
                    if return_model:
                        models.append((j, {'estimator': model, 'config': config}))
    assert np.isfinite(output).all()
    output[ctx['empty'][valid]] = prior[:, None]
    output = np.clip(output, 0, 100)
    record = {'name': name, 'spec': spec, 'scaler': scaler, 'dimension': dimension,
              'heads': dict(models), 'prior': prior, 'fit_indices': fit,
              'feature_source': ctx['feature_source']}
    return (output if selected is None else output[:, :, 0]), record


def fit_predict(ctx, name, y, fit, valid, selected=None, return_model=False):
    predictions, model = _fit_predict(ctx, name, y, fit, valid, selected, return_model)
    if return_model and SPECS[name]['algorithm'] == 'hybrid':
        model['style_train'] = matrix(ctx, SPECS[name])[fit][:, [COLUMNS.index(c) for c in GROUPS[SPECS[name]['group']]]]
    return predictions, model


def cached_grid(ctx, name, y, fit, valid):
    signature = {**ctx['signature'], 'name': name, 'grid': configurations(SPECS[name]),
                 'fit': np.asarray(fit).tolist(), 'valid': np.asarray(valid).tolist(),
                 'labels_fit': hashlib.sha256(np.asarray(y[fit], dtype=np.float64).tobytes()).hexdigest()}
    path = ctx['cache'] / 'fits' / f'{stable_hash(signature)}.npy'
    if path.exists():
        return np.load(path)
    values, _ = fit_predict(ctx, name, y, fit, valid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npy', delete=False) as f:
        temporary = Path(f.name)
    try:
        np.save(temporary, values); os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return values


def tune(ctx, name, y, indices, seed):
    indices = np.asarray(indices); configs = configurations(SPECS[name])
    predictions = np.full((len(indices), 5, len(configs)), np.nan)
    for fit, valid in KFold(3, shuffle=True, random_state=seed).split(indices):
        predictions[valid] = cached_grid(ctx, name, y, indices[fit], indices[valid])
    scores = np.stack([rmse_by_trait(y[indices], predictions[:, :, i]) for i in range(len(configs))], axis=1)
    selected = scores.argmin(1)
    rows = [{'rasgo': trait, 'config_index': i, **config, 'RMSE_interno': float(scores[j, i])}
            for j, trait in enumerate(RASGOS) for i, config in enumerate(configs)]
    return selected, scores, rows


def directory(ctx, name):
    return ctx['root'] / 'data/baselines_v3' / name


def saved(ctx, name):
    path = directory(ctx, name)
    if not (path / 'metadata.json').exists():
        return None
    record = json.loads((path / 'metadata.json').read_text())
    assert record['protocol'] == ctx['data']['protocol']
    assert record['config']['engine_signature'] == ctx['signature'], 'V3 source or implementation changed'
    return {'tables': {k: pd.read_csv(path / f'{k}.csv') for k in ['resumen','por_rasgo','por_fold','por_cobertura']},
            'pred_oof': np.load(path/'pred_oof.npy'), 'pred_test': np.load(path/'pred_test.npy')}


def save(ctx, name, predictions, test, model, config, extras, started):
    tables = result_tables(name, ctx['data'], predictions, time.perf_counter()-started)
    config = {**config, 'feature_source': ctx['feature_source'], 'engine_signature': ctx['signature'],
              'inner_folds': 3, 'alpha_grid': ALPHAS.tolist(), 'empty_policy': 'mean of observed corresponding training targets'}
    save_results(directory(ctx,name), name, ctx['data'], predictions, test, tables, config, model, extras)
    return {'tables': tables, 'pred_oof': predictions, 'pred_test': test}


def validation_shap(ctx, model, valid):
    """Native Tree SHAP on reserved authors; no validation labels are passed."""
    from catboost import Pool
    spec = model['spec']; ids = [COLUMNS.index(c) for c in GROUPS[spec['group']]]
    X = matrix(ctx,spec)[valid][:,ids]; values = np.zeros((len(valid),5,86)); raw = np.empty((len(valid),5))
    for j, head in model['heads'].items():
        estimator = head['estimator']
        phi = estimator.get_feature_importance(data=Pool(X), type='ShapValues', thread_count=2, shap_calc_type='Regular')
        raw[:,j] = estimator.predict(X)
        np.testing.assert_allclose(phi.sum(1),raw[:,j],atol=1e-8,rtol=0)
        values[:,j,ids] = phi[:,:-1]
        values[:,j,-1] = phi[:,-1]
        empty = ctx['empty'][valid]
        values[empty,j] = 0; values[empty,j,-1] = model['prior'][j]; raw[empty,j] = model['prior'][j]
    np.testing.assert_allclose(values.sum(2),raw,atol=1e-8,rtol=0)
    return values, np.clip(raw,0,100)-raw


def run_single(ctx,name):
    old=saved(ctx,name)
    if old is not None: return old
    started=time.perf_counter(); data=ctx['data']; y=data['y_train']; folds=data['folds_train']
    predictions=np.full_like(y,np.nan); search=[]; choices=[]
    is_cat=SPECS[name]['algorithm']=='catboost'
    shap=np.zeros((len(y),5,86)) if is_cat else None
    clipping=np.zeros_like(y) if is_cat else None
    output=directory(ctx,name); output.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        for fold in range(5):
            fit=np.flatnonzero(folds!=fold); valid=np.flatnonzero(folds==fold)
            signature={**ctx['signature'],'name':name,'fold':fold,
                       'training_labels_sha256':hashlib.sha256(y[fit].tobytes()).hexdigest()}
            checkpoint=output/f'outer_{fold}.joblib'
            if checkpoint.exists():
                record=joblib.load(checkpoint); assert record['signature']==signature
            else:
                selected,_,rows=tune(ctx,name,y,fit,SEMILLA+fold+1)
                pred,model=fit_predict(ctx,name,y,fit,valid,selected,True)
                record={'signature':signature,'fit':fit,'valid':valid,'selected':selected,'search':rows,'predictions':pred,'model':model}
                if is_cat:
                    record['shap'],record['clip_correction']=validation_shap(ctx,model,valid)
                    np.testing.assert_allclose(record['shap'].sum(2)+record['clip_correction'],pred,atol=1e-8,rtol=0)
                joblib.dump(record,checkpoint,compress=3)
            predictions[valid]=record['predictions']
            if is_cat:
                shap[valid]=record['shap']; clipping[valid]=record['clip_correction']
            search.extend({'fold':fold,**r} for r in record['search'])
            choices.extend({'fold':fold,'rasgo':trait,**configurations(SPECS[name])[record['selected'][j]]} for j,trait in enumerate(RASGOS))
            print(f'{name} externo {fold}: {rmse_by_trait(y[valid],predictions[valid]).mean():.3f}',flush=True)
        selected,_,rows=tune(ctx,name,y,np.arange(len(y)),SEMILLA+10000)
        test,model=fit_predict(ctx,name,y,np.arange(len(y)),np.arange(len(y),len(ctx['empty'])),selected,True)
    if is_cat:
        np.save(output/'shap_oof.npy',shap); np.save(output/'shap_clip_correction.npy',clipping)
    return save(ctx,name,predictions,test,model,{'spec':SPECS[name],'grid':configurations(SPECS[name]),
                'selection':'traitwise inner OOF RMSE','outer_models_saved':True,
                'shap_validation_only':is_cat},
                {'busqueda_interna':pd.DataFrame(search),'seleccion_por_fold':pd.DataFrame(choices),
                 'busqueda_final':pd.DataFrame(rows),'seleccion_final':pd.DataFrame([
                     {'rasgo':trait,**configurations(SPECS[name])[selected[j]]} for j,trait in enumerate(RASGOS)])},started)


def run_baseline(ctx,name):
    old=saved(ctx,name)
    if old is not None: return old
    data=ctx['data']; y=data['y_train']; started=time.perf_counter()
    if name=='media':
        predictions=np.empty_like(y)
        for fold in range(5):
            valid=data['folds_train']==fold; predictions[valid]=np.nanmean(y[~valid],axis=0)
        test=np.broadcast_to(np.nanmean(y,axis=0),(len(data['test']),5)).copy()
        return save(ctx,name,predictions,test,{'kind':'media','prior':np.nanmean(y,axis=0)}, {},{},started)
    base=lexical_base(ctx).copy(); kinds=['words'] if name=='tfidf_words_ridge' else ['chars'] if name=='tfidf_chars_ridge' else ['words','chars']
    base['counts']={k:base['counts'][k] for k in kinds}; base['contexts']={k:base['contexts'][k] for k in kinds}
    base['weights']={k:1/len(kinds) for k in kinds}
    folder=data['features_dir']
    matrices=[combine_feature_blocks([sparse.load_npz(folder/k/f'X_{s}.npz') for k in kinds],[1/len(kinds)]*len(kinds)) for s in ['train','test']]
    assets={'vectorizers':{k:joblib.load(folder/k/'vectorizer.joblib') for k in kinds},'view_order':kinds,'view_weights':base['weights']}
    result=run_lexical(name,data,base,*matrices,assets)
    return save(ctx,name,result['pred_oof'],result['pred_test'],result['model'],result['config'],result['extra_tables'],started)


def select_family(ctx,y,indices,seed):
    search=[]; choices={}; scores=[]
    for name in FAMILIES:
        selected,grid,rows=tune(ctx,name,y,indices,seed)
        search.extend({'family':name,**r} for r in rows); choices[name]=selected
        scores.append(float(grid[np.arange(5),selected].mean()))
    best=FAMILIES[int(np.argmin(scores))]
    return best,choices[best],search,dict(zip(FAMILIES,scores))


def run_selector(ctx):
    old=saved(ctx,SELECTION)
    if old is not None: return old
    started=time.perf_counter(); data=ctx['data']; y=data['y_train']; predictions=np.empty_like(y); search=[]; choices=[]
    with threadpool_limits(limits=2):
        for fold in range(5):
            fit=np.flatnonzero(data['folds_train']!=fold); valid=np.flatnonzero(data['folds_train']==fold)
            family,selected,rows,scores=select_family(ctx,y,fit,SEMILLA+fold+1)
            predictions[valid],_=fit_predict(ctx,family,y,fit,valid,selected)
            np.testing.assert_allclose(predictions[valid],np.load(directory(ctx,family)/'pred_oof.npy')[valid],atol=1e-8,rtol=0)
            search.extend({'fold':fold,**r} for r in rows)
            choices.extend({'fold':fold,'family':name,'RMSE_interno_medio':score,'selected':name==family} for name,score in scores.items())
        family,selected,rows,scores=select_family(ctx,y,np.arange(len(y)),SEMILLA+10000)
        test,model=fit_predict(ctx,family,y,np.arange(len(y)),np.arange(len(y),len(ctx['empty'])),selected,True)
    return save(ctx,SELECTION,predictions,test,model,{'families':FAMILIES,'final_family':family,'selection':'mean of five internally tuned trait RMSEs'},
                {'busqueda_interna':pd.DataFrame(search),'seleccion_familia_por_fold':pd.DataFrame(choices),'busqueda_final':pd.DataFrame(rows),
                 'seleccion_familia_final':pd.DataFrame([{'family':name,'RMSE_interno_medio':score,'selected':name==family} for name,score in scores.items()])},started)


def calibration(ctx,y,indices,seed,fixed=None):
    indices=np.asarray(indices); predictions=np.full((len(indices),2,5),np.nan); assignments=np.full(len(indices),-1); rows=[]
    base=lexical_base(ctx)
    for meta,(fit,valid) in enumerate(KFold(3,shuffle=True,random_state=seed).split(indices)):
        inner_seed=seed+1000+meta+1
        selected_tf,_=inner_grid(base,y,indices[fit],inner_seed)
        predictions[valid,0]=base_predict(base,y,indices[fit],indices[valid],selected_tf)
        if fixed is None:
            family,selected,_,scores=select_family(ctx,y,indices[fit],inner_seed)
        else:
            family=fixed; selected,grid,_=tune(ctx,family,y,indices[fit],inner_seed)
            scores={family:float(grid[np.arange(5),selected].mean())}
        predictions[valid,1],_=fit_predict(ctx,family,y,indices[fit],indices[valid],selected)
        assignments[valid]=meta
        rows.extend({'meta_fold':meta,'family':name,'RMSE_interno_medio':score,'selected':name==family,
                     'inner_seed':inner_seed,'training_indices_sha256':hashlib.sha256(indices[fit].tobytes()).hexdigest()} for name,score in scores.items())
        print(f'Calibración {fixed or "selector"} semilla {seed} meta {meta}: {family}',flush=True)
    return predictions,assignments,rows


def run_fusion(ctx,name=FUSION):
    old=saved(ctx,name)
    if old is not None: return old
    fixed=GROUP_FUSIONS.get(name); right=SELECTION if fixed is None else fixed
    started=time.perf_counter(); data=ctx['data']; y=data['y_train']; folds=data['folds_train']
    parents=['tfidf_words_chars_ridge',right]
    for parent in parents:
        assert saved(ctx,parent) is not None
    bases=[np.load(directory(ctx,parent)/'pred_oof.npy') for parent in parents]
    predictions=np.empty_like(y); weights_rows=[]; calibration_rows=[]; family_rows=[]
    with threadpool_limits(limits=2):
        for fold in [0,1,2,3,4,'final']:
            fit=np.arange(len(y)) if fold=='final' else np.flatnonzero(folds!=fold)
            seed=SEMILLA+10000 if fold=='final' else SEMILLA+fold+1
            signature={**ctx['signature'],'fusion':name,'fold':fold,'training_labels_sha256':hashlib.sha256(y[fit].tobytes()).hexdigest()}
            path=directory(ctx,name)/f'calibration_{fold}.joblib'; path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                cache=joblib.load(path); assert cache['signature']==signature
                cal,meta_folds,rows=cache['predictions'],cache['meta_folds'],cache['families']
            else:
                cal,meta_folds,rows=calibration(ctx,y,fit,seed,fixed)
                joblib.dump({'signature':signature,'predictions':cal,'meta_folds':meta_folds,'families':rows},path,compress=3)
            weights=convex_weights(y[fit],cal[:,0],cal[:,1])
            weights_rows.extend({'fold':fold,'rasgo':trait,'peso_estilo':float(weights[j]),'peso_tfidf':float(1-weights[j])} for j,trait in enumerate(RASGOS))
            family_rows.extend({'outer_fold':fold,**row} for row in rows)
            for local,author in enumerate(fit):
                calibration_rows.append({'outer_fold':fold,'author_row':int(author),'meta_fold':int(meta_folds[local]),
                                         **{f'{kind}_{trait}':cal[local,b,j] for b,kind in enumerate(['tfidf','estilo']) for j,trait in enumerate(RASGOS)}})
            if fold!='final':
                valid=np.flatnonzero(folds==fold); predictions[valid]=fuse_predictions(bases[0][valid],bases[1][valid],weights)
                print(f'{name} externo {fold}: {rmse_by_trait(y[valid],predictions[valid]).mean():.3f}',flush=True)
    test=fuse_predictions(*[np.load(directory(ctx,parent)/'pred_test.npy') for parent in parents],weights)
    model={'kind':'fusion_v3','weights_estilo':weights,'tfidf_model':joblib.load(directory(ctx,parents[0])/'modelo.joblib'),
           'estilo_model':joblib.load(directory(ctx,parents[1])/'modelo.joblib')}
    frame=pd.DataFrame(weights_rows)
    return save(ctx,name,predictions,test,model,{'fixed_group':fixed,'base_selection_inside_meta_training':fixed is None,
                'meta_folds':3,'base_tuning_folds':3,'parents':[fingerprint(directory(ctx,parent)/'metadata.json') for parent in parents]},
                {'pesos_por_fold':frame[frame.fold!='final'],'pesos_finales':frame[frame.fold=='final'].drop(columns='fold'),
                 'calibracion_oof':pd.DataFrame(calibration_rows),'familias_meta_entrenamiento':pd.DataFrame(family_rows)},started)


def predict_model(ctx,record,valid):
    if record.get('kind')=='media':
        return np.broadcast_to(record['prior'],(len(valid),5)).copy()
    if record.get('kind')=='fusion_v3':
        return fuse_predictions(predict_model(ctx,record['tfidf_model'],valid),predict_model(ctx,record['estilo_model'],valid),record['weights_estilo'])
    if 'spec' not in record:
        assert np.all(valid>=len(ctx['data']['train']))
        matrices=[sparse.load_npz(ctx['data']['features_dir']/k/'X_test.npz')[valid-len(ctx['data']['train'])] for k in record['view_order']]
        X=combine_feature_blocks(matrices,[record['view_weights'][k] for k in record['view_order']])
        return predict_ridge(record,X)
    spec=record['spec']; ids=[COLUMNS.index(c) for c in GROUPS[spec['group']]]
    raw=matrix(ctx,spec)[valid][:,ids]; B=record['scaler'].transform(raw); predictions=np.empty((len(valid),5))
    if spec['algorithm']=='hybrid':
        fit=record['fit_indices']; _,Vlex=lexical_grams(ctx,fit,valid)
        A=record['scaler'].transform(record['style_train'])/np.sqrt(record['dimension']); Bd=B/np.sqrt(record['dimension'])
        for j,head in record['heads'].items():
            w=head['config']['style_weight']; local=np.searchsorted(fit,head['observed_global'])
            V=(1-w)*Vlex[:,local]+w*(Bd@A[local].T)
            V=V-V.mean(1)[:,None]-head['column_mean'][None,:]+head['column_mean'].mean()
            predictions[:,j]=V@head['dual']+head['prior']
            if w==0:
                predictions[np.count_nonzero(Vlex,axis=1)==0,j]=record['prior'][j]
    else:
        for j,head in record['heads'].items():
            predictions[:,j]=B@head['coef']+head['intercept'] if spec['algorithm']=='ridge' else head['estimator'].predict(raw if spec['algorithm']=='catboost' else B)
    predictions[ctx['empty'][valid]]=record['prior']
    return np.clip(predictions,0,100)


def prime_meta(ctx,outer,meta):
    y=ctx['data']['y_train']; folds=ctx['data']['folds_train']
    indices=np.arange(len(y)) if outer=='final' else np.flatnonzero(folds!=int(outer))
    seed=SEMILLA+10000 if outer=='final' else SEMILLA+int(outer)+1
    fit,_=list(KFold(3,shuffle=True,random_state=seed).split(indices))[meta]
    names=list(dict.fromkeys([*FAMILIES,*GROUP_FUSIONS.values()]))
    with threadpool_limits(limits=2):
        inner_grid(lexical_base(ctx),y,indices[fit],seed+1000+meta+1)
        for name in names:
            tune(ctx,name,y,indices[fit],seed+1000+meta+1)
    print(f'Precomputación meta completa: externo {outer}, meta {meta}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['models','baselines','selector','fusion','prime'],default='models')
    parser.add_argument('--models',nargs='*')
    parser.add_argument('--outer',default='final'); parser.add_argument('--meta',type=int,default=0)
    args=parser.parse_args(); ctx=context()
    if args.task=='prime':
        prime_meta(ctx,args.outer,args.meta)
    elif args.task=='selector':
        run_selector(ctx)
    elif args.task=='fusion':
        for name in args.models or [FUSION,*GROUP_FUSIONS]: run_fusion(ctx,name)
    elif args.task=='baselines':
        for name in args.models or ['media',*TFIDF_MODELS]: run_baseline(ctx,name)
    else:
        for name in args.models or SPECS: run_single(ctx,name)


if __name__=='__main__':
    main()

