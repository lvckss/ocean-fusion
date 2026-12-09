"""Read-only OOF analysis: corpus correction, group ablations, paired errors, SHAP."""

import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from baselines.common import RASGOS
from baselines.estilo_v3 import context, SPECS, GROUPS, FUSION, SELECTION, GROUP_FUSIONS
from baselines.estilo_v3_suite import MODELS, SHAP_MODELS, FIXED85
from baselines.paired_oof import export as export_stability
from baselines.representation_diagnostics import correlation, residual_table
from features.estilo_dataset import COLUMNS
from features.estilo_families import FAMILIES, FEATURE_FAMILY
from features.tfidf import fingerprint

REFERENCE='tfidf_words_chars_ridge'


def shap_tables(ctx,output):
    data=ctx['data']; n=len(data['train']); folds=data['folds_train']; use=data['posts_train']>0
    labels=data['y_train']; reference=np.load(ctx['root']/'data/baselines_v3'/REFERENCE/'pred_oof.npy')
    feature_rows=[]; family_rows=[]; association=[]
    for model in SHAP_MODELS:
        path=ctx['root']/'data/baselines_v3'/model
        values=np.load(path/'shap_oof.npy'); clip=np.load(path/'shap_clip_correction.npy')
        pred=np.load(path/'pred_oof.npy')
        assert values.shape==(n,5,86)
        np.testing.assert_allclose(values.sum(2)+clip,pred,atol=1e-8,rtol=0)
        grouped=sum(values[:,:,[COLUMNS.index(f) for f in columns]].sum(2) for columns in FAMILIES.values())
        np.testing.assert_allclose(grouped,values[:,:,:85].sum(2),atol=1e-10,rtol=0)
        for j,trait in enumerate(RASGOS):
            importance=abs(values[use,j,:85]).mean(0)
            ranks=np.argsort(np.argsort(-importance))+1
            fold_ranks=[]
            for fold in range(5):
                within=use&(folds==fold)
                imp=abs(values[within,j,:85]).mean(0)
                fold_ranks.append(np.argsort(np.argsort(-imp))+1)
            fold_ranks=np.stack(fold_ranks)
            active=set(GROUPS[SPECS[model]['group']])
            for k,feature in enumerate(COLUMNS):
                if feature not in active: continue
                feature_rows.append({'modelo':model,'rasgo':trait,'feature':feature,'familia':FEATURE_FAMILY[feature],
                                     'mean_abs_SHAP':float(importance[k]),'mean_signed_SHAP':float(values[use,j,k].mean()),
                                     'rank':int(ranks[k]),'folds_in_top10':int((fold_ranks[:,k]<=10).sum()),
                                     'best_fold_rank':int(fold_ranks[:,k].min()),'worst_fold_rank':int(fold_ranks[:,k].max())})
            for family,features in FAMILIES.items():
                ids=[COLUMNS.index(f) for f in features]
                phi=values[:,j,ids].sum(1)
                family_rows.append({'modelo':model,'rasgo':trait,'familia':family,
                                    'mean_abs_sum_SHAP':float(abs(phi[use]).mean()),
                                    'sum_mean_abs_SHAP':float(importance[ids].sum()),
                                    'mean_signed_sum_SHAP':float(phi[use].mean())})
                # Exploratory association on external predictions only. It is
                # neither a feature selector nor a claim of independent gain.
                mask=use&np.isfinite(labels[:,j])
                a=phi.copy(); b=labels[:,j]-reference[:,j]
                for fold in range(5):
                    m=mask&(folds==fold)
                    a[m]-=a[m].mean(); b[m]-=b[m].mean()
                r=correlation(a[mask],b[mask])
                association.append({'modelo':model,'rasgo':trait,'familia':family,'n_observados':int(mask.sum()),
                                    'pearson_con_residuo_tfidf_centrado_por_fold':r,
                                    'spearman_con_residuo_tfidf_centrado_por_fold':float(spearmanr(a[mask],b[mask]).statistic) if np.isfinite(r) else np.nan,
                                    'scope':'descriptive held-out association; not model/feature selection'})
    features=pd.DataFrame(feature_rows); families=pd.DataFrame(family_rows); associations=pd.DataFrame(association)
    features.to_csv(output/'shap_caracteristicas_por_rasgo.csv',index=False)
    families.to_csv(output/'shap_familias_por_rasgo.csv',index=False)
    associations.to_csv(output/'shap_asociacion_con_residuos_tfidf.csv',index=False)
    (output/'familias_predefinidas.json').write_text(json.dumps(FAMILIES,indent=2)+'\n')
    original=features[(features.modelo=='estilo_all85_catboost')&(features.rasgo=='conscientiousness')].sort_values('mean_abs_SHAP',ascending=False)
    original.to_csv(output/'shap_responsabilidad.csv',index=False)
    return features,families,associations


def plots(ctx,output,summary,traits,stability,features,families):
    os.environ.setdefault('MPLCONFIGDIR',str(ctx['root']/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42}):
        def finish(fig,name):
            for suffix in ['png','svg','pdf']:
                fig.savefig(output/f'{name}.{suffix}',dpi=220,bbox_inches='tight',metadata={'Creator':'TECLIN - BIG FIVE (P5)'})
            plt.close(fig)
        keys=[REFERENCE,'estilo_all85_catboost','estilo_writing19_catboost','estilo_lexical66_catboost',
              'estilo_all76_no_mbti_catboost','estilo_combined85_catboost',FUSION,FIXED85,
              'late_fusion_tfidf_writing19','late_fusion_tfidf_lexical66','late_fusion_tfidf_no_mbti76','late_fusion_tfidf_corrected85']
        names=['TF-IDF','85 + CatBoost','19 + CatBoost','66 + CatBoost','76 sin MBTI + CatBoost','85 corregidas + CatBoost',
               'Fusión: selector original','Fusión: 85 fijas','Fusión: 19 escritura','Fusión: 66 léxicas','Fusión: 76 sin MBTI','Fusión: 85 corregidas']
        values=summary.set_index('modelo').loc[keys,'RMSE_OOF_medio'].to_numpy()
        fig,axis=plt.subplots(figsize=(10,6.5),layout='constrained')
        axis.plot(values,np.arange(len(keys)),'o',color='#2166ac'); axis.axvline(values[0],linestyle='--',color='gray')
        axis.set_yticks(range(len(keys)),labels=names); axis.invert_yaxis(); axis.set_xlabel('RMSE OOF medio ↓')
        for i,value in enumerate(values): axis.annotate(f'{value:.3f}',(value,i),xytext=(5,0),textcoords='offset points',va='center')
        axis.margins(x=.18); axis.grid(axis='x',alpha=.2); axis.set_title('Corpus v3: ablación y complementariedad con TF-IDF')
        finish(fig,'ablacion_y_complementariedad')
        fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
        frame=stability['folds']; axes[0].bar(frame.fold,frame.MEDIA,color=['#2166ac' if v<0 else '#b2182b' for v in frame.MEDIA])
        axes[0].axhline(0,color='gray',linewidth=1); axes[0].set_xlabel('Fold externo'); axes[0].set_ylabel('Δ RMSE medio: ensemble − TF-IDF')
        ci=stability['bootstrap']; axes[1].hlines(np.arange(7),ci.IC95_inferior,ci.IC95_superior,color='#2166ac')
        axes[1].scatter(ci.delta_RMSE,np.arange(7),color='#2166ac',s=20)
        axes[1].axvline(0,color='gray',linewidth=1); axes[1].set_yticks(range(7),labels=['A','O','C','E','N','MEDIA','GLOBAL']); axes[1].invert_yaxis()
        axes[1].set_xlabel('Δ RMSE e IC95 bootstrap pareado')
        values=stability['samples'][:,5]; axes[2].hist(values,bins=45,color='#2166ac',alpha=.8); axes[2].axvline(0,color='#b2182b')
        axes[2].set_xlabel('Δ RMSE medio'); axes[2].set_ylabel('Remuestreos por autor')
        fig.suptitle('Estabilidad descriptiva, condicionada a los predictores OOF ajustados')
        finish(fig,'estabilidad_pareada')
        fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
        for j,(trait,axis) in enumerate(zip(RASGOS,axes.flat)):
            frame=features[(features.modelo=='estilo_all85_catboost')&(features.rasgo==trait)].nlargest(12,'mean_abs_SHAP').iloc[::-1]
            colors=['#4daf4a' if f=='mbti' else '#b2182b' if feature in GROUPS['writing19'] else '#2166ac' for f,feature in zip(frame.familia,frame.feature)]
            axis.barh(frame.feature,frame.mean_abs_SHAP,color=colors); axis.set_title(trait); axis.set_xlabel('Media |SHAP| en validación con texto')
        axes.flat[-1].axis('off'); axes.flat[-1].text(.05,.7,'Azul: léxicas\nRojo: escritura\nVerde: MBTI\n\nModelos externos; sin etiquetas\nde validación para ajustar SHAP.\nAtribución predictiva, no causal.',transform=axes.flat[-1].transAxes)
        finish(fig,'shap_cinco_rasgos')
        top=features[(features.modelo=='estilo_all85_catboost')&(features.rasgo=='conscientiousness')].nlargest(6,'mean_abs_SHAP')
        phi=np.load(ctx['root']/'data/baselines_v3/estilo_all85_catboost/shap_oof.npy'); X=ctx['matrices']['original'][:len(ctx['data']['train'])]
        use=ctx['data']['posts_train']>0; j=RASGOS.index('conscientiousness')
        fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
        for axis,feature in zip(axes.flat,top.feature):
            k=COLUMNS.index(feature); axis.scatter(X[use,k],phi[use,j,k],c=ctx['data']['folds_train'][use],cmap='viridis',s=8,alpha=.5)
            axis.axhline(0,color='gray',linewidth=.7); axis.set_xlabel(feature); axis.set_ylabel('SHAP para responsabilidad')
        fig.suptitle('Responsabilidad: dependencia observada en autores de validación')
        finish(fig,'shap_responsabilidad_dependencias')


def export(root):
    ctx=context(root); root=ctx['root']; results=root/'data/baselines_v3'; output=results/'estilo_ablation'; output.mkdir(exist_ok=True)
    data=ctx['data']; y=data['y_train']; reference=np.load(results/REFERENCE/'pred_oof.npy')
    summaries=[]; traits=[]; correlations=[]; old_new=[]; sources={}
    for name in MODELS:
        directory=results/name; record=json.loads((directory/'metadata.json').read_text())
        assert record['protocol']==data['protocol']
        frame=pd.read_csv(directory/'resumen.csv'); summaries.append(frame)
        by_trait=pd.read_csv(directory/'por_rasgo.csv'); by_trait.insert(0,'modelo',name); traits.append(by_trait)
        predictions=np.load(directory/'pred_oof.npy')
        for label,mask in [('todos',np.ones(len(y),bool)),('con_texto',data['posts_train']>0)]:
            corr=residual_table(y,predictions,reference,mask).rename(columns={'RMSE_roberta':'RMSE_modelo','R2_roberta':'R2_modelo','sesgo_roberta':'sesgo_modelo'})
            corr.insert(0,'grupo',label); corr.insert(0,'modelo',name); correlations.append(corr)
        sources[name]={'metadata':fingerprint(directory/'metadata.json'),'oof':fingerprint(directory/'pred_oof.npy')}
        prior=root/'data/baselines_v2'/name
        if (prior/'metadata.json').exists():
            meta=json.loads((prior/'metadata.json').read_text())
            assert {k:v for k,v in meta['protocol'].items() if k!='sources'}=={k:v for k,v in record['protocol'].items() if k!='sources'}
            assert meta['protocol']['sources'][:2]==record['protocol']['sources'][:2]
            old=pd.read_csv(prior/'resumen.csv').iloc[0]; current=frame.iloc[0]
            old_new.append({'modelo':name,'RMSE_medio_v2':old.RMSE_OOF_medio,'RMSE_medio_v3':current.RMSE_OOF_medio,
                            'delta_v3_menos_v2':current.RMSE_OOF_medio-old.RMSE_OOF_medio,
                            'RMSE_global_v2':old.RMSE_OOF_global,'RMSE_global_v3':current.RMSE_OOF_global})
    summary=pd.concat(summaries,ignore_index=True); trait_frame=pd.concat(traits,ignore_index=True)
    scores=trait_frame.pivot(index='modelo',columns='rasgo',values='RMSE_OOF')
    summary['delta_RMSE_medio_vs_tfidf']=summary.RMSE_OOF_medio-scores.loc[REFERENCE,'MEDIA']
    summary.to_csv(output/'resumen.csv',index=False); trait_frame.to_csv(output/'por_rasgo.csv',index=False)
    pd.concat(correlations,ignore_index=True).to_csv(output/'correlaciones_oof.csv',index=False)
    pd.DataFrame(old_new).to_csv(output/'comparacion_v2_v3.csv',index=False)
    pairs=[('escritura_vs_completo_cb','estilo_writing19_catboost','estilo_all85_catboost'),
           ('lexico_vs_completo_cb','estilo_lexical66_catboost','estilo_all85_catboost'),
           ('mbti_dentro_85_cb','estilo_all76_no_mbti_catboost','estilo_all85_catboost'),
           ('mbti_dentro_66_cb','estilo_lexical57_no_mbti_catboost','estilo_lexical66_catboost')]
    pairs += [(f'correccion_{v}','estilo_all85_catboost',f'estilo_{v}85_catboost') for v in ['markers','regex','tokenization','combined']]
    pairs += [(f'aporte_{name}',REFERENCE,name) for name in [FUSION,*GROUP_FUSIONS]]
    contrasts=[]
    for label,a,b in pairs:
        for trait in RASGOS+['MEDIA']:
            contrasts.append({'contraste':label,'referencia':a,'experimento':b,'rasgo':trait,
                              'RMSE_referencia':scores.loc[a,trait],'RMSE_experimento':scores.loc[b,trait],
                              'delta':scores.loc[b,trait]-scores.loc[a,trait]})
    pd.DataFrame(contrasts).to_csv(output/'ablaciones_y_aportes.csv',index=False)
    weights=[]
    for name in [FUSION,*GROUP_FUSIONS]:
        frame=pd.read_csv(results/name/'pesos_finales.csv'); frame.insert(0,'modelo',name); weights.append(frame)
    pd.concat(weights,ignore_index=True).to_csv(output/'pesos_finales_fusiones.csv',index=False)
    stability=export_stability(ctx)
    features,families,associations=shap_tables(ctx,output)
    plots(ctx,output,summary,trait_frame,stability,features,families)
    manifest={'sources':sources,'protocol':data['protocol'],'corpus':fingerprint(root/'data/processed_v3/manifest.json'),
              'suite_source':fingerprint(root/'baselines/estilo_v3_suite.py'),
              'manual_filter_review':json.loads((root/'data/processed_v3/manual_review.json').read_text()),
              'manual_features':fingerprint(root/'data/features_v3/estilo/manifest.json'),
              'feature_families_source':fingerprint(root/'features/estilo_families.py'),
              'shap':{'scope':'external validation authors only, native CatBoost Tree SHAP, no labels passed',
                      'source_docs':'https://catboost.ai/docs/en/concepts/shap-values',
                      'empty_policy':'zero feature attributions and training prior as baseline',
                      'clipping':'stored separately; SHAP + baseline + clip correction equals deployed OOF prediction',
                      'correlated_columns':'attributions can split credit between correlated variables; not causal or validated psychological effects'},
              'no_external_labels_used_for_model_or_feature_selection':True,
              'family_association_is_descriptive_not_proof_of_standalone_complementarity':True,
              'complementarity_test':'prespecified feature-group models and traitwise fusion with nested tuning/calibration',
              'bootstrap_scope':stability['summary']['limitations']}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=output/'estudio_manual_v3.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for path in output.rglob('*'):
            if path.is_file() and path.suffix in ['.csv','.json','.png','.svg','.pdf','.npy']:
                z.write(path,str(path.relative_to(output)))
        for name in MODELS:
            for path in (results/name).iterdir():
                if path.suffix in ['.csv','.json']:
                    z.write(path,f'models/{name}/{path.name}')
                elif path.name in ['shap_oof.npy','shap_clip_correction.npy']:
                    z.write(path,f'models/{name}/{path.name}')
        for filename in ['manifest.json','manual_review.json','summary.json','excluded_results.csv','supplemental_audit.json']:
            z.write(root/'data/processed_v3'/filename,f'corpus/{filename}')
        z.write(root/'features/estilo.py','extractor_original/estilo.py')
        z.write(root/'preprocessing/bigfive_results_review.json','corpus/review_catalog.json')
        for relative in ['preprocessing/bigfive_results.py','preprocessing/verify_bigfive_review.py',
                         'features/estilo_v3.py','features/estilo_families.py','baselines/estilo_v3.py',
                         'baselines/estilo_v3_suite.py','baselines/paired_oof.py','baselines/estilo_v3_analysis.py',
                         'pyproject.toml','uv.lock']:
            z.write(root/relative,f'code/{relative}')
    return {'output_dir':output,'summary':summary,'traits':trait_frame,'comparisons':pd.DataFrame(contrasts),
            'stability':stability,'shap_features':features,'shap_families':families,'archive':archive}


if __name__=='__main__':
    export(Path(__file__).resolve().parents[1])
