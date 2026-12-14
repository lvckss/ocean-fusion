"""Training-only fusion selection and post-hoc quantitative OOF reporting."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold
import torch

from bigfive.corpus import TRAITS
from bigfive.models import convex_weights, fuse_predictions, metrics
from bigfive.mil import atomic_numpy
from bigfive.post_embeddings import atomic_json, fingerprint
from experiments.semantic_mil.analysis import atomic_csv, atomic_npz


class ExistingEnsemble:
    def __init__(self, root, data, protocol):
        self.root = Path(root) / 'experiments/results/v3'
        self.data, self.protocol = data, protocol
        self.name = 'late_fusion_tfidf_estilo'
        self.directory = self.root / self.name
        metadata = json.loads((self.directory / 'metadata.json').read_text())
        expected = hashlib.sha256(data['folds'].astype(np.int32).tobytes()).hexdigest()
        if metadata['protocol']['fold_hash'] != expected:
            raise ValueError('Existing ensemble uses different outer folds')
        self.base_oof = np.load(self.directory / 'pred_oof.npy')
        self.base_test = np.load(self.directory / 'pred_test.npy')
        self.reference_names = ['tfidf_words_chars_ridge','estilo_all85_catboost',self.name]
        self.references = {name:np.load(self.root / name / 'pred_oof.npy') for name in self.reference_names}
        self.parent_names = ['tfidf_words_chars_ridge','estilo_selected_nested']
        self.parent_oof = [np.load(self.root / name / 'pred_oof.npy') for name in self.parent_names]
        self.parent_test = [np.load(self.root / name / 'pred_test.npy') for name in self.parent_names]
        paths = [self.directory / f'calibration_{fold}.joblib' for fold in [0,1,2,3,4,'final']]
        paths += [self.root / name / file for name in set(self.reference_names+self.parent_names)
                  for file in ['metadata.json','pred_oof.npy','pred_test.npy']]
        self.fingerprints = {str(p):fingerprint(p)['sha256'] for p in paths}

    def calibration(self, fold, fit, valid):
        saved = joblib.load(self.directory / f'calibration_{fold}.joblib')
        signature = saved['signature']
        if signature['training_labels_sha256'] != hashlib.sha256(self.data['y'][fit].tobytes()).hexdigest():
            raise ValueError('Existing calibration training labels/indices changed')
        if signature['fold'] != fold or signature['fusion'] != self.name:
            raise ValueError('Wrong ensemble calibration fold')
        seed = self.protocol['seed']+10000 if fold=='final' else self.protocol['seed']+fold+1
        assignment = np.full(len(fit),-1,dtype=int)
        for i,(_,holdout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(fit)):
            assignment[holdout] = i
        np.testing.assert_array_equal(assignment,saved['meta_folds'])
        raw = saved['predictions']
        if raw.shape != (len(fit),2,5) or not np.isfinite(raw).all():
            raise ValueError('Existing branch calibration is invalid')
        style_weight = convex_weights(self.data['y'][fit],raw[:,0],raw[:,1])
        design = fuse_predictions(raw[:,0],raw[:,1],style_weight)
        parents = self.parent_test if fold=='final' else [p[valid] for p in self.parent_oof]
        base = self.base_test if fold=='final' else self.base_oof[valid]
        np.testing.assert_allclose(fuse_predictions(*parents,style_weight),base,atol=1e-8,rtol=0)
        # This is META TRAINING design, not an unbiased evaluation of the
        # learned base ensemble on the same authors. Its raw parent columns
        # are crossfitted, and the complete two-stage stack is evaluated only
        # on the untouched outer fold.
        return {'raw':raw,'design':design,'style_weight':style_weight,'base':base,
                'meta_folds':assignment}


def select_fusion(y_fit, base_design, base_prediction, candidates):
    """All inputs except heldout predictions belong solely to outer TRAIN."""
    weights, predictions, training_predictions, training_errors = {},{},{},{}
    for name,value in candidates.items():
        weight = convex_weights(y_fit,base_design,value['calibration'])
        weights[name] = weight
        predictions[name] = fuse_predictions(base_prediction,value['predictions'],weight)
        training_predictions[name] = fuse_predictions(base_design,value['calibration'],weight)
        training_errors[name] = np.asarray([
            np.mean((y_fit[np.isfinite(y_fit[:,j]),j]-training_predictions[name][np.isfinite(y_fit[:,j]),j])**2)
            for j in range(5)])
    best = np.asarray([np.mean((y_fit[np.isfinite(y_fit[:,j]),j]-base_design[np.isfinite(y_fit[:,j]),j])**2)
                       for j in range(5)])
    selected, selected_weights = ['existing_ensemble']*5,np.zeros(5)
    output = np.asarray(base_prediction).copy()
    for name in sorted(candidates):
        improve = training_errors[name] < best-1e-12
        for j in np.flatnonzero(improve):
            best[j] = training_errors[name][j]
            selected[j] = name; selected_weights[j] = weights[name][j]
            output[:,j] = predictions[name][:,j]
    return {'weights':weights,'predictions':predictions,'selected':selected,
            'selected_weights':selected_weights,'selected_prediction':output,
            'training_mse':{name:value.tolist() for name,value in training_errors.items()}}


def paired_bootstrap(y, baseline, prediction, folds, repetitions=2000, seed=20261125):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(folds==fold) for fold in np.unique(folds)]
    deltas = np.empty((repetitions,2))
    def scores(indices,p):
        target = y[indices]; estimate = p[indices]; mask = np.isfinite(target)
        squared = np.where(mask,(estimate-np.nan_to_num(target))**2,0)
        traits = np.sqrt(squared.sum(0)/mask.sum(0))
        return np.asarray([np.sqrt(squared.sum()/mask.sum()),traits.mean()])
    for b in range(repetitions):
        indices = np.concatenate([rng.choice(group,len(group),replace=True) for group in groups])
        deltas[b] = scores(indices,prediction)-scores(indices,baseline)
    actual = scores(np.arange(len(y)),prediction)-scores(np.arange(len(y)),baseline)
    return {'delta_RMSE_global':float(actual[0]),'delta_RMSE_medio':float(actual[1]),
            'global_CI95_low':float(np.quantile(deltas[:,0],.025)),
            'global_CI95_high':float(np.quantile(deltas[:,0],.975)),
            'medio_CI95_low':float(np.quantile(deltas[:,1],.025)),
            'medio_CI95_high':float(np.quantile(deltas[:,1],.975)),
            'bootstrap_fraction_improved':float((deltas[:,1]<0).mean())}


def _metric_row(name,y,prediction,**extra):
    value = metrics(y,prediction)
    return {'modelo':name,'RMSE_OOF_global':value['RMSE_global'],'RMSE_OOF_medio':value['RMSE_medio'],
            **value['por_rasgo'],**extra}


def _read_csvs(paths):
    frames=[]
    for path in paths:
        try:
            frame = pd.read_csv(path)
            if len(frame): frames.append(frame)
        except pd.errors.EmptyDataError:
            pass
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()


def fusion_and_report(root, output, data, protocol, baseline):
    """Called after every semantic combination has complete outer and final fits."""
    root,output = Path(root),Path(output)
    y,folds = data['y'],data['folds']; names=[]; results={}
    for encoder in protocol['encoders']:
        for kind in protocol['architectures']:
            name=f'{encoder}__{kind}'; names.append(name)
            results[name] = {fold:torch.load(output / name / f'fold_{fold}/result.pt',weights_only=False)
                             for fold in [0,1,2,3,4,'final']}
    directory = output / 'fusion'; directory.mkdir(exist_ok=True)
    fused = {name:np.empty_like(y) for name in names}; selected_oof=np.empty_like(y)
    all_weights,selection,calibration_search = [],[],[]
    for fold in [0,1,2,3,4,'final']:
        fit = np.arange(len(y)) if fold=='final' else np.flatnonzero(folds!=fold)
        valid = np.arange(len(y),len(data['authors'])) if fold=='final' else np.flatnonzero(folds==fold)
        parent = baseline.calibration(fold,fit,valid)
        for name in names:
            np.testing.assert_array_equal(results[name][fold]['meta_folds'],parent['meta_folds'])
        candidates = {name:{'calibration':results[name][fold]['calibration'],
                           'predictions':results[name][fold]['predictions']} for name in names}
        record=select_fusion(y[fit],parent['design'],parent['base'],candidates)
        if fold=='final':
            selected_test=record['selected_prediction']
            for name in names:
                path=directory / name; path.mkdir(exist_ok=True)
                atomic_numpy(path / 'pred_test.npy',record['predictions'][name])
        else:
            selected_oof[valid]=record['selected_prediction']
            for name in names: fused[name][valid]=record['predictions'][name]
        for name in names:
            all_weights.extend({'fold':fold,'modelo':name,'rasgo':trait,'peso_semantico':float(record['weights'][name][j]),
                                'peso_estilo_en_base':float(parent['style_weight'][j]),
                                'training_labels_sha256':hashlib.sha256(y[fit].tobytes()).hexdigest()}
                               for j,trait in enumerate(TRAITS))
            calibration_search.extend({'fold':fold,'modelo':name,'rasgo':trait,'training_mse':value}
                                      for trait,value in zip(TRAITS,record['training_mse'][name]))
        selection.extend({'fold':fold,'rasgo':trait,'modelo':record['selected'][j],
                          'peso_semantico':float(record['selected_weights'][j])} for j,trait in enumerate(TRAITS))
        atomic_npz(directory / f'calibration_{fold}.npz',fit=fit,meta_folds=parent['meta_folds'],
                   base_raw_crossfit=parent['raw'],base_meta_training_design=parent['design'],
                   semantic_crossfit=np.stack([candidates[name]['calibration'] for name in names]),names=np.asarray(names))
    atomic_numpy(directory / 'selector_pred_oof.npy',selected_oof)
    atomic_numpy(directory / 'selector_pred_test.npy',selected_test)
    atomic_csv(directory / 'weights.csv',pd.DataFrame(all_weights))
    atomic_csv(directory / 'selected_models.csv',pd.DataFrame(selection))
    atomic_csv(directory / 'calibration_search.csv',pd.DataFrame(calibration_search))
    summary,by_fold,correlations,coverage,paired = [],[],[],[],[]
    predictions={**baseline.references}
    performance={}
    for name in names:
        entry=output / name
        p=np.load(entry / 'pred_oof.npy'); predictions[name]=p
        meta=json.loads((entry / 'summary.json').read_text()); performance[name]=meta
        summary.append(_metric_row(name,y,p,**{k:meta[k] for k in ('training_seconds','inference_seconds',
                        'peak_ram_bytes','peak_vram_reserved_bytes','trainable_parameters')}))
        if (entry / 'pred_oof_seed2.npy').exists():
            second=np.load(entry / 'pred_oof_seed2.npy')
            seed_rows=[_metric_row(name+'__seed2',y,second)]
            atomic_csv(entry / 'seed2_metrics.csv',pd.DataFrame(seed_rows))
        atomic_numpy(directory / name / 'pred_oof.npy',fused[name])
        predictions[name+'__fusion']=fused[name]
    predictions['nested_semantic_fusion_selector']=selected_oof
    for name in baseline.references:
        summary.append(_metric_row(name,y,predictions[name]))
    for name in names:
        summary.append(_metric_row(name+'__fusion',y,fused[name]))
    summary.append(_metric_row('nested_semantic_fusion_selector',y,selected_oof))
    base=baseline.base_oof
    counts=np.asarray([int(row['clean_posts']) for row in pd.read_csv(root / 'data/features_v3/post_embeddings/inputs/authors.csv').to_dict('records')])[:len(y)]
    for name,p in predictions.items():
        for fold in range(5):
            rows=folds==fold
            m=metrics(y[rows],p[rows]); b=metrics(y[rows],base[rows])
            by_fold.append({'modelo':name,'fold':fold,'n_autores':int(rows.sum()),'RMSE_global':m['RMSE_global'],
                            'RMSE_medio':m['RMSE_medio'],**m['por_rasgo'],
                            'delta_vs_ensemble':m['RMSE_medio']-b['RMSE_medio']})
        for label,mask in [('0',counts==0),('1-99',(counts>=1)&(counts<100)),('100-499',(counts>=100)&(counts<500)),
                           ('500-1999',(counts>=500)&(counts<2000)),('2000-4999',(counts>=2000)&(counts<5000)),('5000+',counts>=5000)]:
            if mask.any():
                m=metrics(y[mask],p[mask]); coverage.append({'modelo':name,'posts':label,'n_autores':int(mask.sum()),
                                                           'RMSE_medio':m['RMSE_medio'],'RMSE_global':m['RMSE_global'],**m['por_rasgo']})
        observed=np.isfinite(y)
        author_error=np.where(observed,(p-np.nan_to_num(y))**2,0).sum(1)/observed.sum(1)
        base_error=np.where(observed,(base-np.nan_to_num(y))**2,0).sum(1)/observed.sum(1)
        for i in range(len(y)):
            paired.append({'modelo':name,'author_row':i,'username':data['train'][i]['username'],'fold':int(folds[i]),
                           'posts':int(counts[i]),'MSE_autor':float(author_error[i]),'delta_MSE_autor':float(author_error[i]-base_error[i])})
        if name in names:
            for reference,other in baseline.references.items():
                for j,trait in enumerate(TRAITS):
                    for population,keep in [('all',np.ones(len(y),dtype=bool)),('with_text',counts>0)]:
                        mask=np.isfinite(y[:,j])&keep
                        a,b=p[mask,j]-y[mask,j],other[mask,j]-y[mask,j]
                        correlations.append({'modelo':name,'reference':reference,'rasgo':trait,'population':population,
                                             'prediction_correlation':float(pearsonr(p[mask,j],other[mask,j]).statistic),
                                             'residual_correlation':float(pearsonr(a,b).statistic)})
    bootstrap=[]
    for name in [*[name+'__fusion' for name in names],'nested_semantic_fusion_selector']:
        bootstrap.append({'modelo':name,**paired_bootstrap(y,base,predictions[name],folds,protocol['bootstrap_repetitions'],protocol['seed'])})
    tables={'metrics':pd.DataFrame(summary),'by_fold':pd.DataFrame(by_fold),'by_post_count':pd.DataFrame(coverage),
            'correlations':pd.DataFrame(correlations),'paired_author_errors':pd.DataFrame(paired),
            'fusion_bootstrap':pd.DataFrame(bootstrap)}
    for name,table in tables.items(): atomic_csv(output / f'{name}.csv',table)
    pd_oof=pd.DataFrame(selected_oof,columns=TRAITS); pd_oof.insert(0,'username',[a['username'] for a in data['train']]);pd_oof.insert(1,'fold',folds)
    atomic_csv(directory / 'selector_pred_oof.csv',pd_oof)
    pd_test=pd.DataFrame(selected_test,columns=TRAITS);pd_test.insert(0,'username',[a['username'] for a in data['test']])
    atomic_csv(directory / 'selector_pred_test.csv',pd_test)
    ablations=[];count_relationship=[]
    for encoder in protocol['encoders']:
        for left,right,label in [('mean_ridge','mean_mlp','nonlinear_head'),('mean_mlp','shared','shared_attention'),
                                 ('mean_mlp','htsa','trait_attention'),('shared','htsa','trait_vs_shared')]:
            a,b=f'{encoder}__{left}',f'{encoder}__{right}'
            ma,mb=metrics(y,predictions[a]),metrics(y,predictions[b])
            ablations.append({'encoder':encoder,'contrast':label,'reference':a,'candidate':b,
                              'delta_RMSE_global':mb['RMSE_global']-ma['RMSE_global'],
                              'delta_RMSE_medio':mb['RMSE_medio']-ma['RMSE_medio'],
                              'folds_improved':sum(metrics(y[folds==f],predictions[b][folds==f])['RMSE_medio']<
                                                   metrics(y[folds==f],predictions[a][folds==f])['RMSE_medio'] for f in range(5))})
    paired_frame=tables['paired_author_errors']
    for name in names:
        rows=paired_frame[paired_frame.modelo==name]
        count_relationship.append({'modelo':name,'spearman_log_posts_vs_author_mse':float(spearmanr(np.log1p(rows.posts),rows.MSE_autor).statistic)})
    tables['architecture_ablations']=pd.DataFrame(ablations)
    tables['post_count_relationship']=pd.DataFrame(count_relationship)
    for name in ['architecture_ablations','post_count_relationship']:atomic_csv(output / f'{name}.csv',tables[name])
    attention=[]; stability=[]; trait_similarity=[]
    for name in names:
        if not name.endswith(('__shared','__htsa')): continue
        stats=_read_csvs([output / name / f'attention_seed0/statistics_{fold}.csv' for fold in range(5)])
        stats=stats[stats.posts>1]
        for trait,group in stats.groupby('trait'):
            attention.append({'modelo':name,'rasgo':trait,'authors':len(group),
                              'mean_normalized_entropy':float(group.normalized_entropy.mean()),
                              'mean_effective_fraction':float(group.effective_fraction.mean()),
                              'median_effective_posts':float(group.effective_posts.median()),
                              'near_uniform_fraction':float(group.near_uniform.mean()),
                              'over_concentrated_fraction':float(group.over_concentrated.mean())})
        stable=pd.read_csv(output / name / 'attention_stability.csv')
        for comparison,group in stable.groupby('comparison'):
            stability.append({'modelo':name,'comparison':comparison,'mean_js_divergence':float(group.js_divergence.mean()),
                              'mean_spearman':float(group.spearman.mean()),'mean_top10_overlap':float(group.top10_overlap.mean())})
        pairs=_read_csvs([output / name / f'attention_seed0/trait_pairs_{fold}.csv' for fold in range(5)])
        if len(pairs):
            for (a,b),group in pairs[pairs.posts>1].groupby(['trait_a','trait_b']):
                trait_similarity.append({'modelo':name,'trait_a':a,'trait_b':b,
                                         'mean_js_divergence':float(group.js_divergence.mean()),
                                         'mean_cosine':float(group.cosine.mean()),'mean_spearman':float(group.spearman.mean())})
        else:
            trait_similarity.append({'modelo':name,'trait_a':'all','trait_b':'all','mean_js_divergence':0.,'mean_cosine':1.,'mean_spearman':1.})
    tables['attention_summary']=pd.DataFrame(attention);tables['attention_stability']=pd.DataFrame(stability)
    tables['trait_attention_similarity']=pd.DataFrame(trait_similarity)
    for name in ['attention_summary','attention_stability','trait_attention_similarity']: atomic_csv(output / f'{name}.csv',tables[name])
    # Text snippets only for the predeclared descriptive panel; full post IDs
    # and per-post weights are retained for every evaluation author.
    from bigfive.post_embeddings import PostCorpus
    corpus=PostCorpus(root / 'data/features_v3/post_embeddings/inputs')
    try:
        snippets=[]
        for name in names:
            if not name.endswith(('__shared','__htsa')): continue
            extremes=_read_csvs([output / name / 'attention_seed0/post_extremes_final.csv'])
            panel=np.load(output / name / 'attention_seed0/anchors_final.npz')['authors']
            chosen=extremes[extremes.author_row.isin(panel)].copy()
            chosen['text_snippet']=[text[:400] for text in corpus.texts(chosen.embedding_row.to_numpy(dtype=int))]
            chosen['modelo']=name;snippets.append(chosen)
        atomic_csv(output / 'attention_examples.csv',pd.concat(snippets,ignore_index=True))
    finally: corpus.close()
    write_report(output,tables,protocol)
    for path,sha in baseline.fingerprints.items():
        if fingerprint(path)['sha256'] != sha:
            raise ValueError('An existing branch artifact changed during this study')
    atomic_json(output / 'complete.json',{'complete':True,'models':names,'existing_branches_unchanged':True,
                                         'test_labels_used':False,'fusion_selection':'outer-training-only',
                                         'report':'REPORT.md','code_and_protocol':'run_manifest.json'})


def write_report(output,tables,protocol):
    leaderboard=tables['metrics']; solo=leaderboard[leaderboard.modelo.str.contains('__')&~leaderboard.modelo.str.endswith('__fusion')]
    solo=solo.sort_values('RMSE_OOF_medio'); best=solo.iloc[0]
    base=leaderboard[leaderboard.modelo=='late_fusion_tfidf_estilo'].iloc[0]
    selected=leaderboard[leaderboard.modelo=='nested_semantic_fusion_selector'].iloc[0]
    ci=tables['fusion_bootstrap'].query("modelo == 'nested_semantic_fusion_selector'").iloc[0]
    wins=tables['by_fold'].query("modelo == 'nested_semantic_fusion_selector'").delta_vs_ensemble.lt(0).sum()
    def md(frame, columns):
        frame=frame[columns].copy()
        for column in frame:
            if pd.api.types.is_numeric_dtype(frame[column]): frame[column]=frame[column].map(lambda x:f'{x:.4f}' if pd.notna(x) else '—')
        return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in frame.itertuples(index=False,name=None))
    text=f'''# Rama semántica: embeddings congelados y MIL

Se han completado las 16 combinaciones, con los mismos cinco folds externos de autores y etiquetas ausentes enmascaradas. Todos los posts del corpus v3 se utilizan. No se han ejecutado encoders ni usado etiquetas de test.

## Evaluación individual

El mejor resultado individual observado es **{best.modelo}**, RMSE medio **{best.RMSE_OOF_medio:.4f}** y global **{best.RMSE_OOF_global:.4f}**. Este ranking es descriptivo; escoger su mínimo y volver a reportarlo como estimación de un selector sería optimista.

{md(solo,['modelo','RMSE_OOF_global','RMSE_OOF_medio',*TRAITS,'trainable_parameters','training_seconds','inference_seconds','peak_ram_bytes','peak_vram_reserved_bytes'])}

## Contribución al ensemble

La referencia TF-IDF + estilometría obtiene RMSE medio **{base.RMSE_OOF_medio:.4f}**. El selector semántico estrictamente externo obtiene **{selected.RMSE_OOF_medio:.4f}** (global **{selected.RMSE_OOF_global:.4f}**), diferencia **{selected.RMSE_OOF_medio-base.RMSE_OOF_medio:+.4f}**, mejorando en **{wins}/5** folds. El intervalo bootstrap pareado por autor y estratificado por fold para esa diferencia media es **[{ci.medio_CI95_low:+.4f}, {ci.medio_CI95_high:+.4f}]**.

El intervalo describe incertidumbre de estas predicciones OOF, sin reentrenar cada réplica. Las comparaciones individuales de las 16 fusiones son exploratorias; el selector anidado es la estimación principal. No se escoge una semilla por su puntuación externa.

{md(tables['fusion_bootstrap'],['modelo','delta_RMSE_global','delta_RMSE_medio','medio_CI95_low','medio_CI95_high'])}

## Atención: selectividad y estabilidad

Estos contrastes separan el efecto de la cabeza no lineal del cambio de pooling. Una diferencia negativa favorece al candidato.

{md(tables['architecture_ablations'],list(tables['architecture_ablations'].columns))}

{md(tables['attention_summary'],list(tables['attention_summary'].columns))}

Una fracción efectiva >= 0,95 se marca como casi uniforme; se marca concentración extrema cuando N>=10 y el número efectivo es <=2 o un post supera 0,8 de masa. Son umbrales descriptivos predefinidos, no objetivos de optimización. Los autores con cero o un post no cuentan para estas tasas. La atención compartida utiliza por construcción la misma distribución en los cinco rasgos.

{md(tables['trait_attention_similarity'],list(tables['trait_attention_similarity'].columns))}

{md(tables['attention_stability'],list(tables['attention_stability'].columns))}

Las comparaciones entre semillas fijan configuración y épocas. Entre folds se usa un panel de 24 autores test elegido por hash, sin etiquetas, exclusivamente descriptivo y jamás consultado para seleccionar modelos, épocas o pesos. `attention_examples.csv` muestra textos de mayor y menor peso en ese panel; los IDs completos y pesos de todos los autores evaluados están en cada directorio. **Los pesos de atención no son explicaciones causales.**

## Controles y archivos

Los modelos B/C/D comparten cinco cabezas MLP independientes de anchura 16 y dropout 0,2; solo cambia el pooling. C añade D parámetros de consulta y D añade 5D: la diferencia de capacidad es aproximadamente 1,25 % y 6,25 % frente a B. Las consultas parten cerca de uniforme y no reciben el L2 fuerte que anclaba el MIL anterior. El escalado usa momentos por componente equilibrados por autor, ajustados solo con el train correspondiente; no hay normalización global de train+test.

Tres folds internos generan predicciones de cada candidato fijo. El early stopping ocurre en un 20 % del entrenamiento INTERNO, separado de su validación OOF, y después se reajusta en todo ese entrenamiento. El refit externo usa la mediana de esas épocas. Los candidatos y pesos del stack se seleccionan exclusivamente en entrenamiento externo; nunca se optimizan sobre OOF global de las ramas ni etiquetas externas.

`by_fold.csv`, `by_post_count.csv`, `paired_author_errors.csv`, `correlations.csv`, `fusion/weights.csv` y `fusion/selected_models.csv` permiten revisar folds, volumen, complementariedad y selección. Los checkpoints conservan normalizadores, máscaras, autores de fit, semilla, optimizador y RNG. La RAM se mide por RSS cada 100 ms y VRAM por el máximo reservado por PyTorch; el encoder no reside en GPU. Tiempos de ajuste incluyen la búsqueda interna y la réplica de semilla. Las predicciones de test se generan con train completo, sin puntuarlas ni seleccionar con sus etiquetas.

{md(tables['post_count_relationship'],list(tables['post_count_relationship'].columns))}

La relación entre volumen y error es descriptiva: no identifica un efecto causal de añadir publicaciones. Los bins están prefijados en `by_post_count.csv`.

Protocolo y justificación: `docs/semantic_mil.md`. Fuentes: [Attention-based MIL](https://proceedings.mlr.press/v80/ilse18a.html).
'''
    (output / 'REPORT.md').write_text(text)
    html='<meta charset="utf-8"><title>Big Five semantic MIL</title><h1>Semantic MIL: resultados OOF</h1>'
    for name,table in tables.items():
        if name=='paired_author_errors': continue
        html+=f'<h2>{name}</h2>'+table.to_html(index=False,float_format=lambda x:f'{x:.4f}')
    (output / 'REPORT.html').write_text(html)
