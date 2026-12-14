"""Fit-scoped adapters to existing trainers and the historical C0 ensemble.

No new neural architecture is defined here. ROME stays unimplemented until Q1
has completed. Original result directories remain read-only reuse sources.
"""
import gc
import ast
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import KFold

from bigfive.models import convex_weights,fuse_predictions,metrics
from bigfive.mil import BagStore,digest as native_digest
from experiments.research.protocol import ROOT,SPEC,ProtocolViolation,digest,array_hash,file_hash


def source_identity():
    # Generator/audit implementation is not a fitted numerical dependency.
    # Generated feature values/signatures already bind every numerical input.
    excluded={'generation.py','contexts.py','structured.py','audits.py','audit_certificate.py','assets.py','readiness.py'}
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/'experiments/research').glob('*.py')) if p.name not in excluded}


def link_completed_fits(source,destination):
    """Native trainers still compare exact signatures before using a linked result."""
    source,destination=Path(source),Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    for folder in ('fits','ridge'):
        src=source/folder;dst=destination/folder;dst.mkdir(exist_ok=True)
        if not src.is_dir():continue
        for item in src.iterdir():
            complete=(item/'complete.pt').is_file() if folder=='fits' else item.suffix=='.pt'
            if complete and not (dst/item.name).exists():
                (dst/item.name).symlink_to(item.resolve(),target_is_directory=item.is_dir())


class FeatureBags:
    """One fixed vector per author, for the existing mean+MLP trainer only."""
    def __init__(self,features,empty,source):
        self.means=np.asarray(features,dtype=np.float64)
        if self.means.ndim!=2 or not np.isfinite(self.means).all():raise ProtocolViolation('Neural input needs finite deterministic features')
        self.means=self.means.copy();self.means[np.asarray(empty,bool)]=0
        self.seconds=self.means**2;self.counts=(~np.asarray(empty,bool)).astype(np.int64)
        self.dimension=self.means.shape[1]
        self.source=digest({'features':array_hash(self.means),'empty':array_hash(empty),'source':source})


class SemanticProcedure:
    def __init__(self,data,encoder,architecture,directory,budget=None):
        from experiments.semantic_mil.engine import load_protocol
        self.data,self.encoder,self.architecture=data,encoder,architecture
        self.directory=Path(directory);self.budget=budget;self.protocol=load_protocol()
        self.ntrain=1288
        self.identity=digest({'data':data.source,'encoder':encoder,'architecture':architecture,
                             'protocol':self.protocol,'adapter_source':source_identity()})
        if encoder in self.protocol['encoders']:
            link_completed_fits(ROOT/f'experiments/results/semantic_mil_v1/{encoder}__{architecture}',self.directory)

    def predict(self,targets,valid,seed):
        from experiments.semantic_mil.engine import Trainer,semantic_fold
        targets.assert_predict(valid)
        y=np.full((self.ntrain,5),np.nan);y[targets.ids]=targets.values
        budget=self.budget
        class ScopedTrainer(Trainer):
            def fit(self,kind,candidate,fit,model_seed,**kwargs):
                if not set(map(int,fit))<=set(targets.ids):raise ProtocolViolation('Native trainer requested excluded authors')
                if kwargs.get('stop') is not None and not set(map(int,kwargs['stop']))<=set(targets.ids):
                    raise ProtocolViolation('Native early stopping requested excluded authors')
                if budget:budget.charge(fits=1)
                return super().fit(kind,candidate,fit,model_seed,**kwargs)
            def ridge_grid(self,fit,valid,alphas):
                if budget:budget.charge(fits=len(alphas))
                return super().ridge_grid(fit,valid,alphas)
            def ridge_refit(self,fit,valid,alphas):
                if budget:budget.charge(fits=1)
                return super().ridge_refit(fit,valid,alphas)
        trainer=ScopedTrainer(self.data,y,self.directory,self.protocol,'cuda')
        key=digest({**targets.audit(),'valid':list(map(int,valid)),'seed':int(seed),'procedure':self.identity})
        try:
            with self.budget.measured('cuda') if self.budget else nullcontext():
                record=semantic_fold(trainer,self.architecture,targets.ids,np.asarray(valid),seed,
                                     self.directory/'contexts'/key,anchors=())
            return {'predictions':record['predictions'],'selected':record['selected_candidate'],
                    'inner_scores':record['search_scores'].tolist(),'fit_audit':targets.audit(),
                    'fixed_candidate_calibration':record['fixed_candidate_calibration'],
                    'meta_folds':record['meta_folds'],'model_path':record['model_path']}
        finally:
            # Four large memmaps need not all remain resident while stacking encoders.
            if hasattr(self.data,'X') and hasattr(self.data.X,'_mmap'):
                import mmap
                self.data.X._mmap.madvise(mmap.MADV_DONTNEED)
            gc.collect()


class ArchitectureSelector:
    """Select an encoder's architecture using only crossfit train predictions."""
    def __init__(self,procedures,cache):
        self.procedures=list(procedures);self.cache=Path(cache)
        self.identity=digest([p.identity for p in self.procedures])
    def predict(self,targets,valid,seed):
        targets.assert_predict(valid)
        key=digest({'procedure':self.identity,**targets.audit(),'valid':list(map(int,valid)),'seed':int(seed)})
        path=self.cache/(key+'.joblib')
        if path.exists():return joblib.load(path)
        predictions=np.empty((len(targets.ids),len(self.procedures),5))
        for meta,(fit,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(targets.ids)):
            scope=targets.subset(targets.ids[fit]);rows=targets.ids[heldout]
            for i,procedure in enumerate(self.procedures):
                predictions[heldout,i]=procedure.predict(scope,rows,seed+1000+meta+1)['predictions']
        scores=[metrics(targets.values,predictions[:,i])['RMSE_medio'] for i in range(len(self.procedures))]
        chosen=int(np.argmin(scores));result=self.procedures[chosen].predict(targets,valid,seed)
        result={**result,'architecture_selected':chosen,'architecture_inner_scores':scores}
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');joblib.dump(result,tmp);tmp.replace(path)
        return result


class OriginalEnsemble:
    """Reproduce the existing TFIDF+selected-style procedure inside arbitrary fits."""
    def __init__(self,cache,budget=None):
        from experiments._compat import install
        install()
        from baselines import estilo_v3
        self.native=estilo_v3;self.ctx=estilo_v3.context()
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.budget=budget
        self.ctx['cache']=self.cache/'style'
        self.base=estilo_v3.lexical_base(self.ctx)
        self.base['cache_dir']=self.cache/'lexical_grams';self.base['cv_cache']=self.cache/'lexical_cv'
        # Native cache filenames contain exact fit/predict IDs, fit-label hashes,
        # representation signatures and grids. Only compatible keys can be read.
        reused={}
        for source,destination,pattern in (
            (ROOT/'data/features_v3/estilo_cv_cache/fits',self.ctx['cache']/'fits','*.npy'),
            (ROOT/'data/features_v3/ridge_cv_predictions',self.base['cv_cache'],'*.npz'),
            (ROOT/'data/features_v3/tfidf_gram_cache',self.base['cache_dir'],'*.npz')):
            destination.mkdir(parents=True,exist_ok=True)
            for item in source.glob(pattern):
                link=destination/item.name
                if not link.exists():link.symlink_to(item.resolve())
                reused[str(item.relative_to(ROOT))]=file_hash(item)
        from experiments.autonomy.run import atomic
        atomic(self.cache/'reuse.json',{'signature_checks':'unchanged native exact-context cache keys','files':reused})
        self.identity=digest({'procedure':'historical_C0_ensemble_refit','source':self.ctx['signature'],
                             'adapter_source':source_identity()})
        # Old wrappers hashed every research file, including unrelated docs and
        # resource checks. Reuse only exact fit/target/predict/seed keys whose
        # archived baseline numerical body is byte-for-byte AST equivalent.
        def core(text):
            tree=ast.parse(text);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OriginalEnsemble')
            body=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='predict').body
            def assigns(node,name):return isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)
            start=next(i for i,n in enumerate(body) if assigns(n,'y'));end=next(i for i,n in enumerate(body) if assigns(n,'tmp'))
            return ast.dump(ast.Module(body[start:end],type_ignores=[]),include_attributes=False)
        self.legacy_identities=[];current_core=core(Path(__file__).read_text())
        for receipt in self.cache.parent.parent.glob('autonomous_*/phases/P00/receipt.json'):
            root=receipt.parents[2];state=json.loads((root/'state.json').read_text());accepted=state.get('done',{}).get('p00')
            if not accepted or accepted['evidence_sha256']!=file_hash(receipt):continue
            old=json.loads(receipt.read_text())['leakage_tests']['outer_label_mutation']['source_hashes']
            snapshot=root/'frozen_inputs/experiments/research/native.py'
            if not snapshot.exists() or file_hash(snapshot)!=old['experiments/research/native.py'] or core(snapshot.read_text())!=current_core:continue
            mapping={k:v for k,v in old.items() if k.startswith('experiments/research/') and k.count('/')==2 and k.endswith('.py')}
            identity=digest({'procedure':'historical_C0_ensemble_refit','source':self.ctx['signature'],'adapter_source':mapping})
            if identity!=self.identity and identity not in self.legacy_identities:self.legacy_identities.append(identity)

    def predict(self,targets,valid,seed):
        from baselines import late_fusion
        from baselines.late_fusion import inner_grid,base_predict
        from unittest.mock import patch
        targets.assert_predict(valid)
        key=digest({'procedure':self.identity,**targets.audit(),'valid':list(map(int,valid)),'seed':int(seed)})
        path=self.cache/(key+'.joblib')
        if path.exists():return joblib.load(path)
        for identity in self.legacy_identities:
            oldkey=digest({'procedure':identity,**targets.audit(),'valid':list(map(int,valid)),'seed':int(seed)})
            oldpath=self.cache/(oldkey+'.joblib')
            if not oldpath.exists():continue
            record=joblib.load(oldpath)
            if record['fit_audit']!=targets.audit():raise ProtocolViolation('Historical baseline fit-scope mismatch')
            if record['predictions'].shape!=(len(valid),5) or not np.isfinite(record['predictions']).all():raise ProtocolViolation('Historical baseline predictions invalid')
            return record
        y=np.full_like(self.ctx['data']['y_train'],np.nan);y[targets.ids]=targets.values
        # Purge the reader's full targets before any selection/model function.
        ctx={**self.ctx,'data':{**self.ctx['data'],'y_train':y}}
        # Meter actual fits, including every grid configuration. Cache hits do
        # not spend fictitious fits. Numerical source files remain unchanged.
        original_fit=self.native.fit_predict;original_ridge=late_fusion.ridge_grid
        def metered_fit(context,name,labels,fit,predict,selected=None,return_model=False):
            if not set(map(int,fit))<=set(targets.ids):raise ProtocolViolation('Historical fit requested excluded author labels')
            if self.budget:self.budget.charge(fits=len(self.native.configurations(self.native.SPECS[name])) if selected is None else 1)
            with self.budget.measured('cpu') if self.budget else nullcontext():
                return original_fit(context,name,labels,fit,predict,selected,return_model)
        def metered_ridge(K,V,labels,empty,alphas,*args,**kwargs):
            if self.budget:self.budget.charge(fits=len(alphas))
            with self.budget.measured('cpu') if self.budget else nullcontext():
                return original_ridge(K,V,labels,empty,alphas,*args,**kwargs)
        with patch.object(self.native,'fit_predict',metered_fit),patch.object(late_fusion,'ridge_grid',metered_ridge):
            cal,meta,search=self.native.calibration(ctx,y,targets.ids,seed)
            weights=convex_weights(targets.values,cal[:,0],cal[:,1])
            alpha,_=inner_grid(self.base,y,targets.ids,seed)
            if np.max(valid,initial=-1)>=len(y):
                from bigfive.models import ridge_grid
                K,V=self.native.lexical_grams(ctx,targets.ids,np.asarray(valid))
                alphas=np.unique(alpha)
                if self.budget:self.budget.charge(fits=len(alphas))
                grid=ridge_grid(K,V,targets.values,self.ctx['empty'][valid],alphas)[0]
                left=np.column_stack([grid[:,j,np.flatnonzero(alphas==alpha[j])[0]] for j in range(5)])
            else:left=base_predict(self.base,y,targets.ids,np.asarray(valid),alpha)
            family,configuration,_,scores=self.native.select_family(ctx,y,targets.ids,seed)
            right,_=self.native.fit_predict(ctx,family,y,targets.ids,np.asarray(valid),configuration)
        result={'predictions':fuse_predictions(left,right,weights),'fit_audit':targets.audit(),
                'style_weights':weights,'family':family,'inner_family_scores':scores,
                'calibration':cal,'meta_folds':meta}
        tmp=path.with_suffix('.tmp');joblib.dump(result,tmp);tmp.replace(path)
        return result
