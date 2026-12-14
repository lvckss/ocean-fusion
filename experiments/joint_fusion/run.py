"""Reuse fold-local calibration artifacts for honest outer joint-fusion evaluation."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
for variable in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[variable]='4'

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import torch
from threadpoolctl import threadpool_limits

from bigfive.corpus import TRAITS
from bigfive.fusion import fit_convex_fusion, predict_convex_fusion
from bigfive.mil import atomic_numpy, digest
from bigfive.models import convex_weights, fuse_predictions, metrics, rmse_by_trait
from bigfive.post_embeddings import atomic_json, fingerprint
from experiments.semantic_mil.engine import ROOT, code_signature, dataset, load_protocol
from experiments.semantic_mil.analysis import atomic_csv, atomic_npz
from experiments.semantic_mil.report import ExistingEnsemble

SOURCE=ROOT / 'experiments/results/semantic_mil_v1'
DEFAULT_OUTPUT=ROOT / 'experiments/results/joint_semantic_fusion_v1'
BRANCHES={
    'luar_ridge':'luar__mean_ridge',
    'luar_shared':'luar__shared',
    'luar_htsa':'luar__htsa',
    'luar_mlp':'luar__mean_mlp',
    'qwen_shared':'qwen3__shared',
}
ANCHORS=['original','current_shared']
MODES=['global','trait']
PRIMITIVES=['tfidf','style',*BRANCHES]


def cases():
    result={'base':[]}
    for branch in BRANCHES:result['single_'+branch]=[branch]
    result['all']=list(BRANCHES)
    for branch in BRANCHES:result['without_'+branch]=[b for b in BRANCHES if b!=branch]
    for branch in BRANCHES:
        if branch!='luar_shared':result['shared_plus_'+branch]=['luar_shared',branch]
    result['shared_ridge_htsa']=['luar_shared','luar_ridge','luar_htsa']
    return result


def checked_calibration(record,y_fit,fit,valid,seed,source_code):
    signature=record['signature']
    if not record['complete'] or signature['fit']!=fit.tolist() or signature['valid']!=valid.tolist():
        raise ValueError('Semantic fit/heldout authors differ from the requested outer split')
    if signature['training_labels_sha256']!=hashlib.sha256(y_fit.tobytes()).hexdigest():
        raise ValueError('Semantic training-label hash mismatch')
    if signature['seed']!=seed or signature['code']!=source_code:
        raise ValueError('Semantic seed/source differs from frozen run')
    fixed=np.asarray(record['fixed_candidate_calibration'],dtype=np.float64)
    if fixed.ndim!=3 or fixed.shape[0]!=len(fit) or fixed.shape[2]!=5 or not np.isfinite(fixed).all():
        raise ValueError('Invalid fixed-candidate calibration')
    scores=np.asarray([rmse_by_trait(y_fit,fixed[:,c]) for c in range(fixed.shape[1])])
    if signature['kind']=='mean_ridge':
        selected=scores.argmin(0)
        actual=fixed[np.arange(len(fit))[:,None],selected[None,:],np.arange(5)[None,:]]
        np.testing.assert_array_equal(selected,record['selected_candidate'])
    else:
        selected=int(scores.mean(1).argmin())
        if selected!=record['selected_candidate']:raise ValueError('Semantic candidate selection mismatch')
        actual=fixed[:,selected]
    np.testing.assert_allclose(scores,record['search_scores'],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(actual,record['calibration'])
    if record['predictions'].shape!=(len(valid),5) or not np.isfinite(record['predictions']).all():
        raise ValueError('Invalid outer/test predictions')
    return actual


def load_designs(data,base,source=SOURCE):
    source=Path(source)
    complete=json.loads((source / 'complete.json').read_text())
    if not complete['complete']:raise ValueError('Semantic study has not finished')
    manifest=json.loads((source / 'run_manifest.json').read_text())
    if manifest['code']!=code_signature():raise ValueError('Frozen semantic source changed')
    source_code=digest(manifest['code']);y,folds=data['y'],data['folds']
    fingerprints=dict(base.fingerprints)
    for file in ['complete.json','run_manifest.json']:
        p=source/file;fingerprints[str(p)]=fingerprint(p)['sha256']
    source_oof={};source_test={}
    for branch,name in BRANCHES.items():
        folder=source/name
        if not json.loads((folder/'complete.json').read_text())['complete']:raise ValueError(name)
        source_oof[branch]=np.load(folder/'pred_oof.npy')
        source_test[branch]=np.load(folder/'pred_test.npy')
        for file in ['complete.json','summary.json','pred_oof.npy','pred_test.npy']:
            path=folder/file;fingerprints[str(path)]=fingerprint(path)['sha256']
        for file in ['pred_oof.npy','pred_test.npy']:
            path=source/'fusion'/name/file;fingerprints[str(path)]=fingerprint(path)['sha256']
    current=source/'fusion/luar__shared'
    current_oof=np.load(current/'pred_oof.npy');current_test=np.load(current/'pred_test.npy')
    for file in ['pred_oof.npy','pred_test.npy']:
        p=current/file;fingerprints[str(p)]=fingerprint(p)['sha256']
    designs={}
    for fold in [0,1,2,3,4,'final']:
        fit=np.arange(len(y)) if fold=='final' else np.flatnonzero(folds!=fold)
        valid=np.arange(len(y),len(data['authors'])) if fold=='final' else np.flatnonzero(folds==fold)
        seed=load_protocol()['seed']+10000 if fold=='final' else load_protocol()['seed']+fold+1
        parent=base.calibration(fold,fit,valid)
        cal,heldout={},{}
        for branch,name in BRANCHES.items():
            path=source/name/f'fold_{fold}/result.pt'
            fingerprints[str(path)]=fingerprint(path)['sha256']
            record=torch.load(path,map_location='cpu',weights_only=False)
            cal[branch]=checked_calibration(record,y[fit],fit,valid,seed,source_code)
            np.testing.assert_array_equal(record['meta_folds'],parent['meta_folds'])
            heldout[branch]=record['predictions']
            reference=source_test[branch] if fold=='final' else source_oof[branch][valid]
            np.testing.assert_array_equal(heldout[branch],reference)
        shared_weight=convex_weights(y[fit],parent['design'],cal['luar_shared'])
        design_current=fuse_predictions(parent['design'],cal['luar_shared'],shared_weight)
        prediction_current=fuse_predictions(parent['base'],heldout['luar_shared'],shared_weight)
        np.testing.assert_allclose(prediction_current,current_test if fold=='final' else current_oof[valid],atol=1e-10,rtol=0)
        designs[fold]={'fit':fit,'valid':valid,'meta_folds':parent['meta_folds'],
                       'style_weight':parent['style_weight'],'shared_weight':shared_weight,
                       'calibration':cal,'heldout':heldout,
                       'base_design':{'original':parent['design'],'current_shared':design_current},
                       'base_heldout':{'original':parent['base'],'current_shared':prediction_current}}
    return designs,fingerprints,{'original':base.base_oof,'current_shared':current_oof},source_oof


def effective_weights(direct,branch_names,anchor,style_weight,shared_weight):
    """Expand a frozen composite anchor into TF-IDF, style and five semantics."""
    result=np.zeros((5,len(PRIMITIVES)),dtype=np.float64)
    for j in range(5):
        underlying=direct[j,0]*(1-shared_weight[j] if anchor=='current_shared' else 1.)
        result[j,0]=underlying*(1-style_weight[j]);result[j,1]=underlying*style_weight[j]
        if anchor=='current_shared':result[j,PRIMITIVES.index('luar_shared')]+=direct[j,0]*shared_weight[j]
        for k,branch in enumerate(branch_names[1:],1):result[j,PRIMITIVES.index(branch)]+=direct[j,k]
    np.testing.assert_allclose(result.sum(1),1,atol=1e-10,rtol=0)
    return result


def bootstrap_scores(y,predictions,folds,repetitions=2000,seed=20261125):
    """Common paired author resamples, stratified by original outer fold."""
    names=list(predictions);rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(folds==f) for f in np.unique(folds)]
    counts=np.zeros((repetitions,len(y)),dtype=np.float64)
    for b in range(repetitions):
        rows=np.concatenate([rng.choice(group,len(group),replace=True) for group in groups])
        counts[b]=np.bincount(rows,minlength=len(y))
    mask=np.isfinite(y);safe=np.nan_to_num(y)
    squared=np.stack([np.where(mask,(predictions[name]-safe)**2,0) for name in names])
    totals=np.einsum('bn,mnt->bmt',counts,squared,optimize=True)
    observed=counts@mask.astype(np.float64)
    by_trait=np.sqrt(totals/observed[:,None,:])
    means=by_trait.mean(2);global_=np.sqrt(totals.sum(2)/observed.sum(1)[:,None])
    return {name:{'mean':means[:,i],'global':global_[:,i],'traits':by_trait[:,i]} for i,name in enumerate(names)}


def comparison(candidate,reference,y,predictions,boots,folds):
    A,B=metrics(y,predictions[candidate]),metrics(y,predictions[reference])
    dm=boots[candidate]['mean']-boots[reference]['mean']
    dg=boots[candidate]['global']-boots[reference]['global']
    delta_traits={f'delta_{t}':A['por_rasgo'][t]-B['por_rasgo'][t] for t in TRAITS}
    fold_delta=[metrics(y[folds==f],predictions[candidate][folds==f])['RMSE_medio']-
                metrics(y[folds==f],predictions[reference][folds==f])['RMSE_medio'] for f in range(5)]
    return {'candidate':candidate,'reference':reference,
            'delta_RMSE_medio':A['RMSE_medio']-B['RMSE_medio'],
            'delta_RMSE_global':A['RMSE_global']-B['RMSE_global'],**delta_traits,
            'medio_CI95_low':float(np.quantile(dm,.025)),'medio_CI95_high':float(np.quantile(dm,.975)),
            'global_CI95_low':float(np.quantile(dg,.025)),'global_CI95_high':float(np.quantile(dg,.975)),
            'bootstrap_fraction_improved':float((dm<0).mean()),'folds_improved':int((np.asarray(fold_delta)<0).sum()),
            'fold_delta_std':float(np.std(fold_delta,ddof=1))}


def run(output=DEFAULT_OUTPUT,repetitions=2000):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    data=dataset(ROOT);y,folds=data['y'],data['folds'];base=ExistingEnsemble(ROOT,data,load_protocol())
    designs,sources,references,individuals=load_designs(data,base)
    count_path=ROOT/'data/processed_v3/authors_summary.csv'
    count_table=pd.read_csv(count_path).set_index('username')
    counts=np.asarray([int(count_table.loc[a['username'],'clean_posts']) for a in data['authors']])
    for path in [count_path,ROOT/'data/authors_train.csv',ROOT/'data/authors_test.csv',ROOT/'data/features_v3/tfidf_full/folds.csv']:
        sources[str(path)]=fingerprint(path)['sha256']
    protocol={'version':1,'anchors':ANCHORS,'modes':MODES,'cases':cases(),'branches':BRANCHES,
              'constraint':'nonnegative weights summing to one; no intercept',
              'objective':'mean of five independently masked trait MSEs',
              'regularization':'none; exact simplex active-set solve, no fusion hyperparameters',
              'outer_folds':5,'inner_folds':3,'seed':20261125,'bootstrap_repetitions':repetitions,
              'labels_masks_and_author_order':'unchanged from v3 and semantic_mil_v1',
              'source_reuse':'fold-local inner crossfit/meta-training designs and untouched outer predictions',
              'posthoc_family_choice':'exploratory families fixed by user after earlier OOF inspection',
              'encoder_inference':False,'embedding_files_loaded':False,'base_models_refitted':False,
              'test_labels_used':False}
    code={str(p.relative_to(ROOT)):fingerprint(p)['sha256'] for p in
          [ROOT/'bigfive/fusion.py',Path(__file__).resolve()]}
    signature={'protocol':protocol,'code':code,'sources':sources}
    manifest=output/'run_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=signature:
        raise ValueError('Existing joint-fusion output has different sources/protocol/code')
    atomic_json(manifest,signature)
    predictions={};weights=[];effective=[];fold_rows=[];training=[];model_names=[]
    for anchor in ANCHORS:
        for mode in MODES:
            for case,subset in cases().items():
                name=f'{anchor}__{mode}__{case}';model_names.append(name)
                directory=output/'models'/name;directory.mkdir(parents=True,exist_ok=True)
                oof=np.empty_like(y);started=time.perf_counter()
                for fold,design in designs.items():
                    fit,valid=design['fit'],design['valid'];branch_names=['base',*subset]
                    train=np.stack([design['base_design'][anchor],*[design['calibration'][b] for b in subset]],axis=1)
                    heldout=np.stack([design['base_heldout'][anchor],*[design['heldout'][b] for b in subset]],axis=1)
                    fit_labels=y[fit]
                    record=fit_convex_fusion(fit_labels,train,mode)
                    estimate=predict_convex_fusion(record,heldout)
                    empty=counts[valid]==0
                    np.testing.assert_allclose(estimate[empty],np.broadcast_to(np.nanmean(fit_labels,axis=0),estimate[empty].shape),atol=1e-10,rtol=0)
                    meta_prediction=predict_convex_fusion(record,train)
                    record.update(branch_names=branch_names,anchor=anchor,mode=mode,case=case,fold=fold,
                                  fit=fit.tolist(),valid=valid.tolist(),
                                  training_labels_sha256=hashlib.sha256(fit_labels.tobytes()).hexdigest(),
                                  training_meta_RMSE=metrics(fit_labels,meta_prediction),
                                  weights=record['weights'].tolist(),
                                  test_labels_used=False)
                    if fold=='final':
                        atomic_numpy(directory/'pred_test.npy',estimate)
                        frame=pd.DataFrame(estimate,columns=TRAITS);frame.insert(0,'username',[a['username'] for a in data['test']])
                        atomic_csv(directory/'pred_test.csv',frame)
                    else:
                        oof[valid]=estimate
                        m=metrics(y[valid],estimate)
                        fold_rows.append({'modelo':name,'anchor':anchor,'mode':mode,'case':case,'fold':fold,
                                          'RMSE_medio':m['RMSE_medio'],'RMSE_global':m['RMSE_global'],**m['por_rasgo']})
                    W=np.asarray(record['weights'])
                    E=effective_weights(W,branch_names,anchor,design['style_weight'],design['shared_weight'])
                    for j,trait in enumerate(TRAITS):
                        for branch in ['base',*BRANCHES]:
                            value=W[j,branch_names.index(branch)] if branch in branch_names else 0.
                            weights.append({'modelo':name,'anchor':anchor,'mode':mode,'case':case,'fold':fold,
                                            'rasgo':trait,'branch':branch,'weight':float(value)})
                        for k,branch in enumerate(PRIMITIVES):
                            effective.append({'modelo':name,'anchor':anchor,'mode':mode,'case':case,'fold':fold,
                                              'rasgo':trait,'branch':branch,'weight':float(E[j,k])})
                    training.append({'modelo':name,'fold':fold,'train_only_label_hash':record['training_labels_sha256'],
                                     'train_authors':len(fit),'heldout_authors':len(valid),
                                     'max_kkt_violation':max(d['kkt_violation'] for d in record['diagnostics'])})
                    atomic_json(directory/f'fold_{fold}.json',record)
                predictions[name]=oof;atomic_numpy(directory/'pred_oof.npy',oof)
                frame=pd.DataFrame(oof,columns=TRAITS);frame.insert(0,'username',[a['username'] for a in data['train']]);frame.insert(1,'fold',folds)
                atomic_csv(directory/'pred_oof.csv',frame)
                atomic_json(directory/'complete.json',{'complete':True,'seconds':time.perf_counter()-started})
                print('Finished',name,metrics(y,oof)['RMSE_medio'],flush=True)
    equivalence=[]
    for branch,name in BRANCHES.items():
        current=output/'models'/f'original__trait__single_{branch}'
        previous=SOURCE/'fusion'/name
        for split in ['oof','test']:
            actual=np.load(current/f'pred_{split}.npy');expected=np.load(previous/f'pred_{split}.npy')
            np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=0)
            equivalence.append({'branch':branch,'split':split,'max_absolute_difference':float(np.max(np.abs(actual-expected)))})
    atomic_json(output/'equivalence_verification.json',{'complete':True,'previous_single_fusions_reproduced':equivalence,
                                                      'empty_author_fold_priors_preserved':True})
    predictions.update({'reference_original':references['original'],'reference_current_shared':references['current_shared']})
    for name,p in individuals.items():predictions['individual_'+name]=p
    rows=[]
    for name,p in predictions.items():
        m=metrics(y,p);rows.append({'modelo':name,'RMSE_medio':m['RMSE_medio'],'RMSE_global':m['RMSE_global'],**m['por_rasgo']})
    metric_frame=pd.DataFrame(rows);atomic_csv(output/'metrics.csv',metric_frame)
    atomic_csv(output/'by_fold.csv',pd.DataFrame(fold_rows))
    weight_frame=pd.DataFrame(weights);effective_frame=pd.DataFrame(effective)
    for label,frame in [('direct',weight_frame),('effective',effective_frame)]:
        atomic_csv(output/f'weights_{label}.csv',frame)
        atomic_csv(output/f'weights_{label}_final.csv',frame[frame.fold=='final'])
        numeric=frame[frame.fold!='final']
        grouped=numeric.groupby(['modelo','anchor','mode','case','rasgo','branch']).weight
        summary=grouped.agg(['mean','std','min','max','median']).reset_index()
        nonzero=grouped.apply(lambda values:int((values>1e-6).sum())).reset_index(name='nonzero_folds')
        summary=summary.merge(nonzero,on=['modelo','anchor','mode','case','rasgo','branch'])
        atomic_csv(output/f'weight_stability_{label}.csv',summary)
    atomic_csv(output/'solver_verification.csv',pd.DataFrame(training))
    print('Paired author bootstrap',repetitions,flush=True)
    boots=bootstrap_scores(y,predictions,folds,repetitions)
    comparisons=[]
    for anchor in ANCHORS:
        for mode in MODES:
            prefix=f'{anchor}__{mode}__'
            for case in cases():
                if case!='base':
                    comparisons.append({'contrast':'vs_anchor','anchor':anchor,'mode':mode,'branch':'all' if case=='all' else case,
                                        **comparison(prefix+case,prefix+'base',y,predictions,boots,folds)})
            for branch in BRANCHES:
                comparisons.append({'contrast':'leave_one_out_refit','anchor':anchor,'mode':mode,'branch':branch,
                                    **comparison(prefix+'all',prefix+'without_'+branch,y,predictions,boots,folds)})
                if branch!='luar_shared':
                    comparisons.append({'contrast':'added_when_shared_present','anchor':anchor,'mode':mode,'branch':branch,
                                        **comparison(prefix+'shared_plus_'+branch,prefix+'single_luar_shared',y,predictions,boots,folds)})
            comparisons.append({'contrast':'htsa_given_shared_and_ridge','anchor':anchor,'mode':mode,'branch':'luar_htsa',
                                **comparison(prefix+'shared_ridge_htsa',prefix+'shared_plus_luar_ridge',y,predictions,boots,folds)})
        for case in cases():
            comparisons.append({'contrast':'trait_vs_global','anchor':anchor,'mode':'trait_minus_global','branch':case,
                                **comparison(f'{anchor}__trait__{case}',f'{anchor}__global__{case}',y,predictions,boots,folds)})
    contrast_frame=pd.DataFrame(comparisons);atomic_csv(output/'paired_comparisons.csv',contrast_frame)
    atomic_csv(output/'htsa_ablations.csv',contrast_frame[contrast_frame.branch=='luar_htsa'])
    errors=[];mask=np.isfinite(y);safe=np.nan_to_num(y)
    base_error=np.where(mask,(references['current_shared']-safe)**2,0).sum(1)/mask.sum(1)
    for name in model_names:
        error=np.where(mask,(predictions[name]-safe)**2,0).sum(1)/mask.sum(1)
        for i in range(len(y)):
            errors.append({'modelo':name,'author_row':i,'username':data['train'][i]['username'],'fold':int(folds[i]),
                           'MSE_author':float(error[i]),'delta_MSE_vs_current_shared':float(error[i]-base_error[i])})
    atomic_csv(output/'paired_author_errors.csv',pd.DataFrame(errors))
    correlations=[];branches={**references,**individuals}
    for a,b in itertools.combinations(branches,2):
        for j,trait in enumerate(TRAITS):
            use=mask[:,j];A,B=branches[a][use,j],branches[b][use,j]
            correlations.append({'branch_a':a,'branch_b':b,'rasgo':trait,
                                 'prediction_correlation':float(pearsonr(A,B).statistic),
                                 'residual_correlation':float(pearsonr(A-y[use,j],B-y[use,j]).statistic)})
    atomic_csv(output/'branch_correlations.csv',pd.DataFrame(correlations))
    write_report(output,metric_frame,contrast_frame,weight_frame,effective_frame,pd.DataFrame(fold_rows))
    for path,sha in sources.items():
        if fingerprint(path)['sha256']!=sha:raise ValueError(f'Protected input changed: {path}')
    atomic_json(output/'complete.json',{'complete':True,'configurations':len(model_names),'source_artifacts_unchanged':True,
                                       'embeddings_generated':False,'base_models_retrained':False,'test_labels_used':False,
                                       'report':'REPORT.md','sources':'run_manifest.json'})
    print('COMPLETE',output,flush=True)


def write_report(output,metrics_frame,contrasts,weights,effective,folds):
    def md(frame,columns=None):
        frame=frame.copy() if columns is None else frame[columns].copy()
        for column in frame:
            if pd.api.types.is_numeric_dtype(frame[column]):
                frame[column]=frame[column].map(lambda v:f'{v:.5f}' if pd.notna(v) else '—')
        return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in frame.itertuples(index=False,name=None))
    overview=metrics_frame[metrics_frame.modelo.str.endswith('__all')|metrics_frame.modelo.str.startswith('reference_')]
    htsa=contrasts[(contrasts.branch=='luar_htsa')&(contrasts.contrast.isin(['leave_one_out_refit','added_when_shared_present','htsa_given_shared_and_ridge']))]
    conclusions=[]
    for anchor in ANCHORS:
        baseline=metrics_frame[metrics_frame.modelo=='reference_'+anchor].iloc[0]
        for mode in MODES:
            name=f'{anchor}__{mode}__all';row=metrics_frame[metrics_frame.modelo==name].iloc[0]
            delta=contrasts[(contrasts.candidate==name)&(contrasts.contrast=='vs_anchor')].iloc[0]
            removal=htsa[(htsa.anchor==anchor)&(htsa['mode']==mode)&(htsa.contrast=='leave_one_out_refit')].iloc[0]
            active=weights[(weights.modelo==name)&(weights.fold!='final')&(weights.branch=='luar_htsa')]
            conclusions.append(f'- **{anchor}, {mode}**: RMSE medio {row.RMSE_medio:.5f}, global {row.RMSE_global:.5f}; '
                               f'diferencia media frente a su base {row.RMSE_medio-baseline.RMSE_medio:+.5f} '
                               f'(IC bootstrap [{delta.medio_CI95_low:+.5f}, {delta.medio_CI95_high:+.5f}], '
                               f'{int(delta.folds_improved)}/5 folds mejoran). Añadir HTSA al resto del conjunto cambia '
                               f'el RMSE medio {removal.delta_RMSE_medio:+.5f} '
                               f'(IC [{removal.medio_CI95_low:+.5f}, {removal.medio_CI95_high:+.5f}]); '
                               f'peso HTSA positivo en {int((active.weight>1e-6).sum())}/25 pares fold–rasgo.')
    lines=['# Fusión conjunta de ramas semánticas','',
           'Cinco folds externos originales, mismas máscaras y autores. Pesos ajustados exclusivamente con los diseños de calibración del train externo. Ninguna etiqueta externa ni de test selecciona pesos. No se cargan ni generan embeddings ni se reajustan encoders o modelos base.','',
           '## Bases y modalidades','',
           '`original`: ensemble TF-IDF + estilometría. `current_shared`: la mejor fusión previa observada, que ya añade LUAR Shared. Sus proporciones internas se mantienen según cada ajuste externo. Se conserva esa dependencia en las ablaciones: quitar la columna Shared adicional NO elimina Shared dentro de current_shared. La base original permite la ablación limpia de Shared.','',
           '`global`: un único vector de seis pesos para los cinco rasgos, sobre las seis entradas compuestas. `trait`: cinco vectores independientes. Los pesos son no negativos, suman uno y no hay intercepto. Se minimiza la media de cinco MSE con máscaras independientes. El problema convexo se resuelve enumerando soportes, con comprobación KKT; no hay hiperparámetros de fusión seleccionados con OOF externo.','',
           md(overview,['modelo','RMSE_medio','RMSE_global',*TRAITS]),'',
           '## Conclusiones cuantitativas','',*conclusions,'',
           '## Aportación condicional de HTSA','',
           'Las diferencias son candidato menos referencia: valores negativos favorecen añadir HTSA. En leave-one-out se reajustan todos los pesos sin la rama, conservando el resto del protocolo. El bootstrap es pareado por autor y estratificado por fold; no reentrena modelos ni corrige la selección histórica de familias.','',
           md(htsa,['anchor','mode','contrast','delta_RMSE_medio','delta_RMSE_global','medio_CI95_low','medio_CI95_high','folds_improved',*['delta_'+t for t in TRAITS]]),'']
    for anchor in ANCHORS:
        for mode in MODES:
            name=f'{anchor}__{mode}__all'
            stability=weights[(weights.modelo==name)&(weights.fold!='final')].groupby(['rasgo','branch']).weight.agg(['mean','std']).reset_index()
            stability['mean_sd']=[f'{a:.4f} ± {b:.4f}' for a,b in zip(stability['mean'],stability['std'])]
            lines += [f'## Pesos finales: {anchor}, {mode}','',
                      'Ajustados con todo train y su calibración interna; nunca con etiquetas de test.','',
                      md(weights[(weights.modelo==name)&(weights.fold=='final')].pivot(index='rasgo',columns='branch',values='weight').reindex(TRAITS).reset_index()),'',
                      'Pesos equivalentes después de expandir la base compuesta:','',
                      md(effective[(effective.modelo==name)&(effective.fold=='final')].pivot(index='rasgo',columns='branch',values='weight').reindex(TRAITS).reset_index()),'',
                      'Media ± desviación típica de los pesos directos en los cinco ajustes externos:','',
                      md(stability.pivot(index='rasgo',columns='branch',values='mean_sd').reindex(TRAITS).reset_index()),'',
                      'Resultados por fold:','',md(folds[folds.modelo==name],['fold','RMSE_medio','RMSE_global',*TRAITS]),'']
    lines+=['## Estabilidad e interpretación','',
            '`weight_stability_direct.csv` y `weight_stability_effective.csv` registran media, desviación típica, rango, mediana y número de folds con peso positivo. Cinco folds con train solapado describen variabilidad, no cinco réplicas independientes. Las ramas LUAR están correlacionadas: un peso alto o inestable no demuestra por sí solo complementariedad; se contrasta con las ablaciones y sus errores pareados.','',
            'Los pesos efectivos cuentan la parte de Shared dentro de la base current_shared. Incluso con pesos globales directos, los pesos efectivos pueden variar por rasgo porque la base congelada ya tiene mezclas por rasgo.','',
            '## Reutilización y límites del estudio','',
            'Se verifican hashes de etiquetas de fit, identidad y orden de autores, semillas, asignaciones meta, selección de hiperparámetros dentro del train externo, predicciones externas y reproducción exacta de las dos bases. Se reutilizan las calibraciones locales de cada fold, NO el OOF global como diseño de ajuste. Las columnas ya seleccionadas y las combinaciones internas de la base son diseños de entrenamiento meta, no estimaciones independientes de su error después de seleccionar; toda la evaluación reportada procede del fold externo intacto.','',
            'Las familias de esta prueba fueron elegidas tras inspeccionar el estudio OOF anterior. El ajuste de pesos mantiene la separación externa, pero esta comparación es exploratoria condicionada a esa selección histórica. No debe interpretarse el mínimo observado entre modalidades/ablaciones como una nueva estimación independiente de un selector. Las etiquetas de test no se usan; las predicciones finales de todas las variantes quedan disponibles para evaluación futura.','',
            '## Tablas y predicciones','',
            '`metrics.csv`: todas las variantes y RMSE por rasgo. `paired_comparisons.csv`: comparaciones pareadas e intervalos. `htsa_ablations.csv`: controles específicos de HTSA. `by_fold.csv`: métricas por fold. `branch_correlations.csv`: correlaciones de predicción y residuos. `models/`: pesos de cada fold, autores de fit, predicciones OOF y test. `run_manifest.json`: protocolo, fuentes y hashes.','']
    (output/'REPORT.md').write_text('\n'.join(lines))
    html='<meta charset="utf-8"><h1>Fusión semántica conjunta</h1>'
    for name,frame in [('Todas las métricas',metrics_frame),('Ablaciones HTSA',htsa),('Comparaciones',contrasts),
                       ('Pesos finales',weights[weights.fold=='final']),('Resultados por fold',folds)]:
        html+=f'<h2>{name}</h2>'+frame.to_html(index=False,float_format=lambda x:f'{x:.5f}')
    (output/'REPORT.html').write_text(html)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--bootstrap',type=int,default=2000)
    args=parser.parse_args()
    if args.bootstrap<1:parser.error('Bootstrap repetitions must be positive')
    with threadpool_limits(limits=4):run(args.output,args.bootstrap)


if __name__=='__main__':main()
