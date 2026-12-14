"""Small convex prediction ensembles with global or trait-specific weights.

Enumerating active sets gives the simplex least-squares optimum for the small
number of branches used here. No learned intercept, negative weights, scaling,
regularization search or evaluation labels enter this fitter.
"""

import itertools

import numpy as np


def simplex_least_squares(gram, cross):
    """Minimize w'Qw - 2c'w, w>=0, sum(w)=1, retaining every branch."""
    Q,c=np.asarray(gram,dtype=np.float64),np.asarray(cross,dtype=np.float64)
    n=len(c)
    if Q.shape!=(n,n) or n<1 or not np.isfinite(Q).all() or not np.isfinite(c).all():
        raise ValueError('Expected finite matching Gram/cross arrays')
    if n>8:
        from bigfive._simplex_large import simplex_least_squares_large
        return simplex_least_squares_large(Q,c)
    best=None;best_score=float('inf')
    for size in range(1,n+1):
        for active in itertools.combinations(range(n),size):
            ids=np.asarray(active)
            block=Q[np.ix_(ids,ids)]
            kkt=np.block([[block,np.ones((size,1))],[np.ones((1,size)),np.zeros((1,1))]])
            rhs=np.r_[c[ids],1.]
            candidate=np.linalg.lstsq(kkt,rhs,rcond=1e-12)[0][:size]
            if candidate.min() < -1e-9 or not np.isclose(candidate.sum(),1,atol=1e-8):
                continue
            candidate=np.maximum(candidate,0);candidate/=candidate.sum()
            w=np.zeros(n);w[ids]=candidate
            score=float(w@Q@w-2*c@w)
            # Exact ties prefer the first smaller support (base-only first).
            if best is None or score<best_score-1e-14:
                best,best_score=w,score
    if best is None:
        raise ArithmeticError('No feasible simplex solution')
    gradient=2*(Q@best-c)
    violation=float(max(0,-np.min(gradient-gradient@best)))
    if violation>1e-7:
        raise ArithmeticError(f'Simplex optimality check failed: {violation}')
    return best,{'objective_without_constant':best_score,'kkt_violation':violation}


def fit_convex_fusion(y, predictions, mode='trait'):
    """Input [authors, branches, 5]; only training/calibration rows are allowed.

Global weights minimize equally weighted trait MSE, respecting each trait's
observed-label count. Trait weights minimize five independent masked MSEs.
Predictions are shifted by branch zero to improve numerical conditioning;
this leaves the simplex problem unchanged.
"""
    y,X=np.asarray(y,dtype=np.float64),np.asarray(predictions,dtype=np.float64)
    if y.ndim!=2 or y.shape[1]!=5 or X.ndim!=3 or X.shape[0]!=len(y) or X.shape[2]!=5:
        raise ValueError('Expected author-by-five labels and author-by-branch-by-five predictions')
    if mode not in ('global','trait') or not np.isfinite(X).all():
        raise ValueError('Expected finite predictions and global/trait mode')
    mask=np.isfinite(y);counts=mask.sum(0)
    if not (counts>0).all():
        raise ValueError('Every trait needs observed calibration labels')
    difference=(X-X[:,0:1])/100.
    target=(np.where(mask,y,0)-X[:,0])/100.
    grams=[];crosses=[]
    for trait in range(5):
        A=difference[mask[:,trait],:,trait];b=target[mask[:,trait],trait]
        grams.append(A.T@A/len(A));crosses.append(A.T@b/len(A))
    if mode=='global':
        weights,info=simplex_least_squares(np.mean(grams,axis=0),np.mean(crosses,axis=0))
        weights=np.repeat(weights[None,:],5,axis=0);diagnostics=[info]
    else:
        solutions=[simplex_least_squares(Q,c) for Q,c in zip(grams,crosses)]
        weights=np.stack([solution[0] for solution in solutions]);diagnostics=[s[1] for s in solutions]
    return {'weights':weights,'mode':mode,'observed_labels':counts.tolist(),
            'solver':('exact active-set enumeration on simplex' if X.shape[1]<=8
                      else 'all-branch SLSQP with equality-support polish'),'diagnostics':diagnostics,
            'loss':'equally weighted mean of masked trait MSEs, scaled by 10000'}


def predict_convex_fusion(model, predictions):
    X=np.asarray(predictions,dtype=np.float64);weights=np.asarray(model['weights'])
    if X.ndim!=3 or X.shape[2]!=5 or weights.shape!=(5,X.shape[1]) or not np.isfinite(X).all():
        raise ValueError('Mismatched or nonfinite branch predictions')
    if not np.isfinite(weights).all() or np.any(weights<0) or not np.allclose(weights.sum(1),1,atol=1e-10):
        raise ValueError('Invalid simplex weights')
    return np.clip(np.einsum('nbt,tb->nt',X,weights),0,100)
