"""Fit-local numerical experiments: nested tabular models, kernels and late fusion.

No scheduler, no outer scores, no test targets. Every learned subprocedure is
reselected inside the meta-training authors that produced its calibration row.
"""
from dataclasses import dataclass
from contextlib import nullcontext
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from bigfive.models import ridge_grid, fit_catboost, predict_catboost, metrics
from bigfive.fusion import fit_convex_fusion, predict_convex_fusion
from experiments.research.protocol import Targets, ProtocolViolation, digest, array_hash, file_hash


@dataclass(frozen=True)
class Candidate:
    name: str
    blocks: tuple
    algorithm: str = 'ridge'
    alpha: float = 1.
    style_rbf_gamma: float | None = None
    weights: tuple = ()
    catboost: tuple = ()
    feature_form: str = 'raw'

    def as_dict(self):
        from dataclasses import asdict
        return asdict(self)


class LocalTransform:
    def fit(self, X, *, quantile=False, seed=20261125, center=0.):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or not len(X) or np.isinf(X).any():
            raise ProtocolViolation('Expected nonempty author-by-feature matrix without infinities')
        self.median = np.asarray([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else center for col in X.T])
        filled = np.where(np.isfinite(X), X, self.median)
        self.quantile = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution='normal',
                                            random_state=seed, subsample=None).fit(filled) if quantile else None
        if self.quantile is not None:
            filled = self.quantile.transform(filled)
        self.scaler = StandardScaler().fit(filled)
        self.fit_features_hash = array_hash(X)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.median) or np.isinf(X).any():
            raise ProtocolViolation('Incompatible transform matrix')
        X = np.where(np.isfinite(X), X, self.median)
        if self.quantile is not None:
            X = self.quantile.transform(X)
        return self.scaler.transform(X)


def _kernel_block(raw, name, fit, valid, gamma, seed):
    if hasattr(raw,'fold_features'):
        A,B,proof=raw.fold_features(fit,valid)
        if gamma is not None:raise ProtocolViolation('RBF style must use a separate dense style block')
        a,b=(A@A.T).toarray(),(B@A.T).toarray()
    else:
        transform=LocalTransform().fit(np.asarray(raw)[fit],quantile=gamma is not None,seed=seed)
        A,B=transform.transform(np.asarray(raw)[fit]),transform.transform(np.asarray(raw)[valid])
        if gamma is not None:
            distances=pdist(A,metric='sqeuclidean');positive=distances[distances>0]
            median=float(np.median(positive)) if len(positive) else 1.
            a=np.exp(-gamma*cdist(A,A,metric='sqeuclidean')/median)
            b=np.exp(-gamma*cdist(B,A,metric='sqeuclidean')/median)
        else:median=None;a,b=A@A.T,B@A.T
        proof={'fit_features_hash':transform.fit_features_hash,'fit_median':transform.median.tolist(),'rbf_distance_median':median}
    scale=float(np.trace(a)/max(len(a),1))
    if not np.isfinite(scale) or scale<0:raise ProtocolViolation('Invalid training kernel trace')
    return a,b,{**proof,'training_trace_scale':scale}


def local_kernels(blocks, fit, valid, candidate, seed, *, cache=None):
    """Share exact-context block Grams; every fitted transform remains train-only."""
    weights=candidate.weights or tuple(1/len(candidate.blocks) for _ in candidate.blocks)
    if len(weights)!=len(candidate.blocks) or min(weights)<0 or not np.isclose(sum(weights),1):
        raise ProtocolViolation('Invalid fixed kernel mixture')
    K,V=np.zeros((len(fit),len(fit))),np.zeros((len(valid),len(fit)));audit={}
    for name,weight in zip(candidate.blocks,weights):
        if weight==0:continue
        raw=blocks[name];gamma=candidate.style_rbf_gamma if name=='style' else None
        signature=getattr(raw,'signature',array_hash(raw) if isinstance(raw,np.ndarray) else str(raw))
        key=digest({'kind':'fit-local-kernel-block-v4','source':file_hash(__file__),'features':signature,
                    'fit':list(map(int,fit)),'valid':list(map(int,valid)),'gamma':gamma,'seed':int(seed)})
        path=None if cache is None else Path(cache)/'blocks'/(key+'.joblib')
        if path is not None and path.exists():
            saved=joblib.load(path)
            if saved['signature']!=key:raise ProtocolViolation('Kernel-block cache mismatch')
            a,b,proof=saved['result']
        else:
            a,b,proof=_kernel_block(raw,name,fit,valid,gamma,seed)
            if path is not None:
                path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
                joblib.dump({'signature':key,'result':(a,b,proof)},tmp);tmp.replace(path)
        scale=proof['training_trace_scale']
        if scale>1e-15:K+=weight*a/scale;V+=weight*b/scale
        audit[name]={**proof,'weight':weight}
    return K,V,audit


class RawCounts:
    """Reuse unfiltered train counts; frequency selection and IDF refit per context."""
    def __init__(self, path):
        from scipy import sparse
        self.path = Path(path)
        self.counts = sparse.load_npz(self.path)
        self.signature = {'counts': str(path), 'counts_sha256': file_hash(self.path), 'shape': self.counts.shape,
                          'nnz': self.counts.nnz, 'method': 'training_fold_only_tfidf'}

    def fold_features(self, fit, valid):
        from experiments._compat import install
        install()
        from experiments.scripts.baselines.lexical import fold_tfidf
        A, B, _, _ = fold_tfidf(self.counts, fit, valid, min_df=3, max_features=200000)
        return A, B, {'fit_ids': np.asarray(fit).tolist(), 'feature_count': A.shape[1]}


class TabularProcedure:
    """Hyperparameter/feature-family selection on three internal author folds."""
    def __init__(self, blocks, candidates, cache=None, budget=None, empty=None, source='synthetic'):
        self.blocks = blocks
        self.candidates = list(candidates)
        if not self.candidates or len({c.name for c in self.candidates}) != len(self.candidates):
            raise ProtocolViolation('Candidates must be finite, named and unique')
        self.cache = None if cache is None else Path(cache)
        self.budget = budget
        self.empty = empty
        self.numeric_cache = (Path(budget.study)/'kernel_cache_v4' if budget is not None and hasattr(budget,'study')
                              else None if cache is None else Path(cache)/'shared_kernel_cache_v4')
        signatures = {k: getattr(x, 'signature', array_hash(x) if isinstance(x, np.ndarray) else str(x)) for k, x in blocks.items()}
        self.identity = digest({'kind': 'nested-tabular-v1', 'candidates': [c.as_dict() for c in self.candidates],
                                'features': signatures, 'empty_mask_sha256': None if empty is None else array_hash(empty),
                                'source': source, 'numerical_source_sha256': file_hash(__file__)})

    def _cached(self, kind, signature, build):
        key = digest({'procedure': self.identity, 'kind': kind, **signature})
        path = None if self.cache is None else self.cache / (key + '.joblib')
        if path is not None and path.exists():
            value = joblib.load(path)
            if value['signature'] != key:
                raise ProtocolViolation('Fit-cache signature mismatch')
            return value['result']
        value = build()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp')
            joblib.dump({'signature': key, 'result': value}, temporary)
            temporary.replace(path)
        return value

    def fixed(self, targets, valid, candidate, seed):
        valid = np.asarray(valid, dtype=np.int64)
        targets.assert_predict(valid)
        signature = {**targets.audit(), 'predict_ids': valid.tolist(), 'candidate': candidate.as_dict(), 'seed': int(seed)}
        def build():
            audit = targets.audit()
            with threadpool_limits(limits=4), (self.budget.measured('cpu') if self.budget else nullcontext()):
                if candidate.algorithm in ('ridge', 'kernel'):
                    geometry=candidate.as_dict();geometry.pop('name');geometry.pop('alpha')
                    def same(c):
                        value=c.as_dict();value.pop('name');value.pop('alpha');return value==geometry
                    alphas=sorted({candidate.alpha,*[c.alpha for c in self.candidates if same(c)]})
                    feature_signatures={name:getattr(self.blocks[name],'signature',array_hash(self.blocks[name]) if isinstance(self.blocks[name],np.ndarray) else str(self.blocks[name])) for name in candidate.blocks}
                    group_key=digest({'kind':'multi-alpha-ridge-v4','geometry':geometry,'alphas':alphas,
                        'features':feature_signatures,'fit':targets.audit(),'valid':valid.tolist(),'seed':int(seed),
                        'empty':None if self.empty is None else array_hash(self.empty[valid]),'source':file_hash(__file__)})
                    group_path=None if self.numeric_cache is None else self.numeric_cache/'grids'/(group_key+'.joblib')
                    if group_path is not None and group_path.exists():
                        saved=joblib.load(group_path)
                        if saved['signature']!=group_key:raise ProtocolViolation('Ridge-grid cache mismatch')
                        grid,transform_audit=saved['result']
                    else:
                        if self.budget:self.budget.charge(fits=len(alphas))
                        K,V,transform_audit=local_kernels(self.blocks,targets.ids,valid,candidate,seed,cache=self.numeric_cache)
                        empty=np.zeros(len(valid),bool) if self.empty is None else self.empty[valid]
                        grid,_=ridge_grid(K,V,targets.values,empty,alphas)
                        if group_path is not None:
                            group_path.parent.mkdir(parents=True,exist_ok=True);tmp=group_path.with_suffix('.tmp')
                            joblib.dump({'signature':group_key,'result':(grid,transform_audit)},tmp);tmp.replace(group_path)
                    predictions=grid[:,:,alphas.index(candidate.alpha)]
                elif candidate.algorithm in ('catboost', 'hist'):
                    if self.budget:self.budget.charge(fits=1)
                    transforms, fit_blocks, valid_blocks = {}, [], []
                    for block in candidate.blocks:
                        X = np.asarray(self.blocks[block])
                        t = LocalTransform().fit(X[targets.ids], seed=seed)
                        fit_blocks.append(t.transform(X[targets.ids])); valid_blocks.append(t.transform(X[valid]))
                        transforms[block] = {'fit_features_hash': t.fit_features_hash, 'fit_median': t.median.tolist()}
                    A, B = np.concatenate(fit_blocks, axis=1), np.concatenate(valid_blocks, axis=1)
                    if candidate.algorithm == 'catboost':
                        config = dict(candidate.catboost)
                        if not np.any(np.ptp(A, axis=0) > 0):
                            predictions = np.broadcast_to(np.nanmean(targets.values, 0), (len(valid), 5)).copy()
                        else:
                            model = fit_catboost(A, targets.values, [config] * 5, thread_count=4)
                            predictions = predict_catboost(model, B, np.zeros(len(valid), bool))
                    else:
                        from sklearn.ensemble import HistGradientBoostingRegressor
                        predictions = np.empty((len(valid), 5))
                        for j in range(5):
                            observed = np.isfinite(targets.values[:, j])
                            model = HistGradientBoostingRegressor(max_iter=300, learning_rate=.04,
                                max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1,
                                early_stopping=False, random_state=seed+j)
                            model.fit(A[observed], targets.values[observed, j])
                            predictions[:, j] = model.predict(B)
                    if self.empty is not None:
                        predictions[self.empty[valid]] = np.nanmean(targets.values, 0)
                    transform_audit = transforms
                else:
                    raise ProtocolViolation('Unregistered tabular algorithm')
            predictions = np.clip(predictions, 0, 100)
            if predictions.shape != (len(valid), 5) or not np.isfinite(predictions).all():
                raise ProtocolViolation('Invalid predictions')
            return {'predictions': predictions, 'fit_audit': audit, 'transforms': transform_audit,
                    'candidate': candidate.name, 'seed': int(seed)}
        return self._cached('fixed', signature, build)

    def predict(self, targets, valid, seed):
        targets.assert_predict(valid)
        def build():
            design = np.empty((len(targets.ids), len(self.candidates), 5))
            folds = np.full(len(targets.ids), -1)
            provenance = []
            for i, (train, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(targets.ids)):
                scope = targets.subset(targets.ids[train])
                folds[heldout] = i
                for c, candidate in enumerate(self.candidates):
                    result = self.fixed(scope, targets.ids[heldout], candidate, seed+1000+i+1)
                    design[heldout, c] = result['predictions']
                    provenance.append(result['fit_audit'])
            scores = [metrics(targets.values, design[:, c])['RMSE_medio'] for c in range(len(self.candidates))]
            # Exact ties are deterministic. No outer score is available in this API.
            chosen = min(range(len(scores)), key=lambda c: (scores[c], self.candidates[c].name))
            result = self.fixed(targets, valid, self.candidates[chosen], seed)
            return {**result, 'selected': self.candidates[chosen].name, 'selected_index': chosen,
                    'inner_scores': scores, 'fixed_candidate_calibration': design,
                    'meta_folds': folds, 'calibration_provenance': provenance}
        return self._cached('selected', {**targets.audit(), 'predict_ids': list(map(int, valid)), 'seed': int(seed)}, build)


class StackProcedure:
    """Crossfit the whole tuned stack before deciding inclusion or fusion mode.

    Branches implement predict(Targets, heldout_ids, seed). Neither outer OOF nor
    fitted-on-own-row stack predictions are used to choose inclusion.
    """
    def __init__(self, base, extra, cache=None, margin=.02, modes=('global', 'trait')):
        self.base, self.extra, self.margin, self.modes = base, extra, margin, tuple(modes)
        self.cache = None if cache is None else Path(cache)
        self.identity = digest({'base': base.identity, 'extra': extra.identity, 'margin': margin, 'modes': modes})

    def _fit(self, targets, valid, seed, mode):
        targets.assert_predict(valid)
        key = digest({'procedure': self.identity, **targets.audit(), 'predict_ids': list(map(int, valid)), 'seed': int(seed), 'mode': mode})
        path = None if self.cache is None else self.cache / (key+'.joblib')
        if path is not None and path.exists():
            saved = joblib.load(path)
            if saved['signature'] != key:
                raise ProtocolViolation('Stack cache mismatch')
            return saved['result']
        design = np.empty((len(targets.ids), 2, 5))
        scopes = []
        for meta, (fit, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(targets.ids)):
            inner = targets.subset(targets.ids[fit]); rows = targets.ids[heldout]
            for j, branch in enumerate((self.base, self.extra)):
                design[heldout, j] = branch.predict(inner, rows, seed+1000+meta+1)['predictions']
            scopes.append({'meta_train': inner.ids.tolist(), 'meta_valid': rows.tolist()})
        fusion = fit_convex_fusion(targets.values, design, mode)
        prediction_design = np.stack([b.predict(targets, valid, seed)['predictions'] for b in (self.base, self.extra)], axis=1)
        output = {'predictions': predict_convex_fusion(fusion, prediction_design), 'weights': fusion,
                  'fit_audit': targets.audit(), 'calibration_scopes': scopes, 'calibration': design}
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix('.tmp')
            joblib.dump({'signature': key, 'result': output}, tmp); tmp.replace(path)
        return output

    def predict(self, targets, valid, seed):
        targets.assert_predict(valid)
        # These are predictions of complete stacks fitted without their row.
        baseline = np.empty_like(targets.values)
        combined = {mode: np.empty_like(targets.values) for mode in self.modes}
        for meta, (fit, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(targets.ids)):
            inner = targets.subset(targets.ids[fit]); rows = targets.ids[heldout]; local_seed = seed+1000+meta+1
            baseline[heldout] = self.base.predict(inner, rows, local_seed)['predictions']
            for mode in self.modes:
                combined[mode][heldout] = self._fit(inner, rows, local_seed, mode)['predictions']
        baseline_score = metrics(targets.values, baseline)['RMSE_medio']
        scores = {mode: metrics(targets.values, values)['RMSE_medio'] for mode, values in combined.items()}
        chosen = min(scores, key=lambda mode: (scores[mode], mode != 'global'))
        if baseline_score-scores[chosen] < self.margin:
            return {**self.base.predict(targets, valid, seed), 'extra_included': False,
                    'conditional_inner_gain': baseline_score-scores[chosen], 'fusion_search': scores}
        return {**self._fit(targets, valid, seed, chosen), 'extra_included': True,
                'conditional_inner_gain': baseline_score-scores[chosen], 'selected_mode': chosen, 'fusion_search': scores}


def nested_outer(procedure, y, folds, directory):
    """Seal outer predictions and training receipts without computing outer scores."""
    from bigfive.mil import atomic_numpy
    from experiments.autonomy.run import atomic
    y, folds = np.asarray(y), np.asarray(folds)
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    if set(folds.tolist()) != set(range(5)) or y.shape != (len(folds), 5):
        raise ProtocolViolation('Five fixed outer folds required')
    result = np.empty_like(y)
    receipts = []
    for fold in range(5):
        fit, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        scope = Targets(fit, y[fit])
        record = procedure.predict(scope, valid, 20261125+fold+1)
        result[valid] = record['predictions']
        receipts.append({'outer_fold': fold, 'train_ids': fit.tolist(), 'valid_ids': valid.tolist(),
                         'fit_audit': scope.audit(), 'selected': record.get('selected'),
                         'extra_included': record.get('extra_included')})
    atomic_numpy(directory/'sealed_predictions.npy', result)
    atomic(directory/'fit_receipts.json', {'complete': True, 'procedure': procedure.identity,
           'folds_sha256': array_hash(folds), 'mask_sha256': array_hash(np.isfinite(y)),
           'outer_scores_released': False, 'folds': receipts})
    return result
