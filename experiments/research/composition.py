"""Fit-local selection and simultaneous fusion of complete procedures."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import KFold
from bigfive.models import metrics
from bigfive.fusion import fit_convex_fusion,predict_convex_fusion
from experiments.research.protocol import ROOT,digest,ProtocolViolation,file_hash


def cached(path,key,build):
    path=Path(path)/(key+'.joblib')
    if path.exists():
        value=joblib.load(path)
        if value['signature']!=key:raise ProtocolViolation('Procedure composition cache mismatch')
        return value['result']
    result=build();path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');joblib.dump({'signature':key,'result':result},tmp);tmp.replace(path)
    return result


class ProcedureSelector:
    """Select among full tuned procedures by fresh crossfit within this fit."""
    def __init__(self,procedures,cache):
        self.procedures=dict(procedures);self.cache=Path(cache)
        if not self.procedures:raise ProtocolViolation('Empty procedure selector')
        self.identity=digest({'kind':'full-procedure-selector','branches':{k:v.identity for k,v in self.procedures.items()},
                              'source':file_hash(__file__)})
    def predict(self,targets,valid,seed):
        targets.assert_predict(valid)
        if len(self.procedures)==1:
            name,procedure=next(iter(self.procedures.items()))
            return {**procedure.predict(targets,valid,seed),'procedure_selected':name,
                    'selection_not_needed':'single preregistered admissible procedure'}
        key=digest({'procedure':self.identity,**targets.audit(),'valid':list(map(int,valid)),'seed':int(seed)})
        def build():
            names=list(self.procedures);design=np.empty((len(targets.ids),len(names),5));scopes=[]
            for fold,(fit,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(targets.ids)):
                scope=targets.subset(targets.ids[fit]);rows=targets.ids[heldout]
                for j,name in enumerate(names):
                    design[heldout,j]=self.procedures[name].predict(scope,rows,seed+1000+fold+1)['predictions']
                scopes.append({'fit':scope.audit(),'valid':rows.tolist()})
            scores={name:metrics(targets.values,design[:,j])['RMSE_medio'] for j,name in enumerate(names)}
            chosen=min(names,key=lambda name:(scores[name],names.index(name)))
            record=self.procedures[chosen].predict(targets,valid,seed)
            return {**record,'procedure_selected':chosen,'procedure_inner_scores':scores,
                    'selection_scopes':scopes,'fit_audit':targets.audit()}
        return cached(self.cache,key,build)


class JointFusion:
    """All branches enter a convex simplex; no individual RMSE pruning.

    Weight fitting crossfits the full tuned branches. Global/trait mode and
    optional base-only inclusion are evaluated by crossfitting that entire
    weight-fitting procedure again. No outer OOF enters any of these APIs.
    """
    def __init__(self,branches,cache,margin=.02,allow_base=True):
        self.branches=dict(branches);self.cache=Path(cache);self.margin=margin;self.allow_base=allow_base
        if len(branches)<2:raise ProtocolViolation('Joint fusion needs at least two branches')
        identity={'kind':'simultaneous-full-procedure-fusion','branches':{k:v.identity for k,v in self.branches.items()},
                  'margin':margin,'allow_base':allow_base,'source':file_hash(__file__)}
        if len(branches)>8:
            identity['large_solver_sources']={name:file_hash(ROOT/name) for name in
                ('bigfive/fusion.py','bigfive/_simplex_large.py')}
        self.identity=digest(identity)
    def fit_mode(self,targets,valid,seed,mode):
        targets.assert_predict(valid)
        key=digest({'procedure':self.identity,**targets.audit(),'valid':list(map(int,valid)),'seed':int(seed),'mode':mode})
        def build():
            design=np.empty((len(targets.ids),len(self.branches),5));scopes=[]
            for fold,(fit,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(targets.ids)):
                scope=targets.subset(targets.ids[fit]);rows=targets.ids[heldout]
                for j,branch in enumerate(self.branches.values()):
                    design[heldout,j]=branch.predict(scope,rows,seed+1000+fold+1)['predictions']
                scopes.append({'fit':scope.audit(),'valid':rows.tolist()})
            weights=fit_convex_fusion(targets.values,design,mode)
            heldout=np.stack([branch.predict(targets,valid,seed)['predictions'] for branch in self.branches.values()],1)
            return {'predictions':predict_convex_fusion(weights,heldout),'weights':weights,'branch_names':list(self.branches),
                    'calibration_scopes':scopes,'fit_audit':targets.audit(),'mode':mode}
        return cached(self.cache,key,build)
    def predict(self,targets,valid,seed):
        targets.assert_predict(valid)
        key=digest({'procedure':self.identity,**targets.audit(),'valid':list(map(int,valid)),'seed':int(seed),'kind':'selected'})
        def build():
            modes=('global','trait');design={mode:np.empty_like(targets.values) for mode in modes}
            base=next(iter(self.branches.values()));baseline=np.empty_like(targets.values)
            for fold,(fit,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(targets.ids)):
                scope=targets.subset(targets.ids[fit]);rows=targets.ids[heldout];local_seed=seed+1000+fold+1
                if self.allow_base:baseline[heldout]=base.predict(scope,rows,local_seed)['predictions']
                for mode in modes:design[mode][heldout]=self.fit_mode(scope,rows,local_seed,mode)['predictions']
            scores={mode:metrics(targets.values,prediction)['RMSE_medio'] for mode,prediction in design.items()}
            chosen=min(modes,key=lambda mode:(scores[mode],modes.index(mode)))
            gain=None if not self.allow_base else metrics(targets.values,baseline)['RMSE_medio']-scores[chosen]
            if gain is not None and gain<self.margin:
                return {**base.predict(targets,valid,seed),'extra_included':False,'fusion_inner_scores':scores,'conditional_inner_gain':gain}
            return {**self.fit_mode(targets,valid,seed,chosen),'extra_included':True,'fusion_inner_scores':scores,'conditional_inner_gain':gain}
        return cached(self.cache,key,build)


def marginal_suite(base,components,cache,joint=True):
    """Individual, conditional addition, joint and refitted leave-one-out cases."""
    from experiments.research.tabular import StackProcedure
    cache=Path(cache);result={'base':base}
    for name,procedure in components.items():
        result[name]=procedure;result['base+'+name]=StackProcedure(base,procedure,cache/('base+'+name))
    if joint and components:
        branches={'base':base,**components}
        result['joint']=JointFusion(branches,cache/'joint')
        if len(components)>1:
            for name in components:
                result['without-'+name]=JointFusion({k:v for k,v in branches.items() if k!=name},cache/('without-'+name))
    return result
