"""Paired OOF error diagnostics; authors are the resampling unit.

Bootstrap conditions on already fitted OOF predictors and stratifies by the
original external fold. It does not estimate variability from retraining, and
the five folds are not treated as five independent training experiments.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from baselines.common import RASGOS, SEMILLA, rmse_by_trait
from features.tfidf import fingerprint


def metrics(y,pred):
    observed=np.isfinite(y); traits=rmse_by_trait(y,pred)
    return np.r_[traits,traits.mean(),np.sqrt(np.mean((y[observed]-pred[observed])**2))]


def paired_tables(y,reference,ensemble,folds):
    y,reference,ensemble=map(np.asarray,(y,reference,ensemble)); folds=np.asarray(folds)
    assert y.shape==reference.shape==ensemble.shape and y.shape[1]==5
    observed=np.isfinite(y)
    a=(y-reference)**2; b=(y-ensemble)**2; difference=b-a
    rows=[]
    for i in range(len(y)):
        rows.append({'author_row':i,'fold':int(folds[i]),'n_observados':int(observed[i].sum()),
                     'MSE_referencia':float(np.nanmean(a[i])),'MSE_ensemble':float(np.nanmean(b[i])),
                     'delta_MSE_autor':float(np.nanmean(difference[i])),
                     'estado': 'mejora' if np.nanmean(difference[i]) < -1e-10 else 'empeora' if np.nanmean(difference[i]) > 1e-10 else 'empate',
                     **{f'delta_SE_{trait}':difference[i,j] for j,trait in enumerate(RASGOS)}})
    fold_rows=[]; leave=[]
    for fold in sorted(set(folds)):
        mask=folds==fold; delta=metrics(y[mask],ensemble[mask])-metrics(y[mask],reference[mask])
        fold_rows.append({'fold':int(fold),'n_autores':int(mask.sum()),
                          **dict(zip(RASGOS+['MEDIA','GLOBAL'],delta))})
        delta=metrics(y[~mask],ensemble[~mask])-metrics(y[~mask],reference[~mask])
        leave.append({'fold_excluido':int(fold),'n_autores':int((~mask).sum()),
                      **dict(zip(RASGOS+['MEDIA','GLOBAL'],delta))})
    return pd.DataFrame(rows),pd.DataFrame(fold_rows),pd.DataFrame(leave)


def bootstrap_delta(y,reference,ensemble,folds,resamples=5000,seed=SEMILLA+90000):
    y,reference,ensemble=map(np.asarray,(y,reference,ensemble)); folds=np.asarray(folds)
    observed=np.isfinite(y); mask=observed.astype(np.float64)
    a=np.where(observed,(y-reference)**2,0); b=np.where(observed,(y-ensemble)**2,0)
    rng=np.random.default_rng(seed); samples=np.empty((resamples,7))
    groups=[np.flatnonzero(folds==f) for f in sorted(set(folds))]
    with threadpool_limits(limits=2):
        for start in range(0,resamples,100):
            n=min(100,resamples-start); weights=np.zeros((n,len(y)),dtype=np.int16)
            for ids in groups:
                draw=ids[rng.integers(0,len(ids),size=(n,len(ids)))]
                np.add.at(weights,(np.arange(n)[:,None],draw),1)
                assert np.all(weights[:,ids].sum(1)==len(ids))
            w=weights.astype(np.float64); denominator=w@mask
            mse_a=(w@a)/denominator; mse_b=(w@b)/denominator
            ra,rb=np.sqrt(mse_a),np.sqrt(mse_b)
            global_a=np.sqrt((w@a).sum(1)/denominator.sum(1)); global_b=np.sqrt((w@b).sum(1)/denominator.sum(1))
            samples[start:start+n]=np.c_[rb-ra,rb.mean(1)-ra.mean(1),global_b-global_a]
    point=metrics(y,ensemble)-metrics(y,reference)
    table=pd.DataFrame({'rasgo':RASGOS+['MEDIA','GLOBAL'],'delta_RMSE':point,
                        'IC95_inferior':np.quantile(samples,.025,axis=0),'IC95_superior':np.quantile(samples,.975,axis=0),
                        'fraccion_bootstrap_delta_negativo':(samples<0).mean(0),'resamples':resamples})
    return table,samples


def export(ctx,reference='tfidf_words_chars_ridge',ensemble='late_fusion_tfidf_estilo'):
    root=ctx['root']; output=root/'data/baselines_v3/estilo_ablation/stability'; output.mkdir(parents=True,exist_ok=True)
    folder=root/'data/baselines_v3'; data=ctx['data']; y=data['y_train']; folds=data['folds_train']
    a=np.load(folder/reference/'pred_oof.npy'); b=np.load(folder/ensemble/'pred_oof.npy')
    authors,by_fold,leave=paired_tables(y,a,b,folds)
    authors.insert(1,'username',[r['username'] for r in data['train']])
    previous=set(json.loads((root/'data/processed_v3/summary.json').read_text())['affected_authors'])
    authors['autor_con_revelacion_retirada']=authors.username.isin(previous)
    authors.to_csv(output/'diferencias_pareadas_por_autor.csv',index=False)
    by_fold.to_csv(output/'diferencias_por_fold.csv',index=False)
    leave.to_csv(output/'excluir_un_fold.csv',index=False)
    ci,samples=bootstrap_delta(y,a,b,folds)
    ci.to_csv(output/'bootstrap_pareado.csv',index=False); np.save(output/'bootstrap_deltas.npy',samples)
    long=[]
    for j,trait in enumerate(RASGOS):
        mask=np.isfinite(y[:,j])
        for i in np.flatnonzero(mask):
            ea=y[i,j]-a[i,j]; eb=y[i,j]-b[i,j]
            long.append({'author_row':i,'fold':int(folds[i]),'rasgo':trait,'y':y[i,j],
                         'pred_referencia':a[i,j],'pred_ensemble':b[i,j],
                         'error_referencia':ea,'error_ensemble':eb,'delta_error_cuadratico':eb*eb-ea*ea,
                         'delta_error_absoluto':abs(eb)-abs(ea)})
    pd.DataFrame(long).to_csv(output/'errores_pareados_por_autor_rasgo.csv',index=False)
    summary={'reference':reference,'ensemble':ensemble,'authors':len(y),'observed_labels':int(np.isfinite(y).sum()),
             'fraction_authors_lower_MSE':float((authors.estado=='mejora').mean()),
             'fraction_authors_higher_MSE':float((authors.estado=='empeora').mean()),
             'fraction_authors_equal_MSE':float((authors.estado=='empate').mean()),
             'author_MSE_tie_tolerance':1e-10,
             'folds_with_lower_mean_RMSE':int((by_fold.MEDIA<0).sum()),
             'all_leave_one_fold_out_deltas_negative':bool((leave.MEDIA<0).all()),
             'bootstrap_resamples':5000,'bootstrap_seed':SEMILLA+90000,
             'resampling':'paired author clusters, all traits together, stratified by original external fold',
             'limitations':'Conditional on fitted OOF predictions; excludes retraining/selection variance; folds have overlapping training sets and are not independent replications.',
             'no_labels_used_to_change_models_or_weights':True,
             'source_predictions':{name:fingerprint(folder/name/'pred_oof.npy') for name in [reference,ensemble]},
             'protocol':data['protocol']}
    (output/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    return {'output_dir':output,'authors':authors,'folds':by_fold,'leave_fold_out':leave,'bootstrap':ci,'samples':samples,'summary':summary}
