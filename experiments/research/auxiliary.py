"""Training-context MBTI auxiliary regression and label-free document TFIDF views."""
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from bigfive.features import make_vectorizer
from experiments.research.protocol import ProtocolViolation,array_hash,digest
from experiments.research.tabular import LocalTransform


class DocumentView:
    def __init__(self,documents,kind):
        self.documents=list(documents);self.kind=kind
        self.signature={'kind':kind,'documents_sha256':digest(self.documents)}
    def fold_features(self,fit,valid):
        vectorizer=make_vectorizer(self.kind)
        A=vectorizer.fit_transform([self.documents[i] for i in fit])
        B=vectorizer.transform([self.documents[i] for i in valid])
        return A,B,{'fit_ids':list(map(int,fit)),'vocabulary_sha256':digest({key:int(value) for key,value in vectorizer.vocabulary_.items()}),
                    'idf_sha256':array_hash(vectorizer.idf_)}


class AuxiliaryMBTI:
    """Auxiliary observations are text-derived; only training authors may fit them."""
    def __init__(self,text_features,axis_values,observed,budget=None):
        self.budget=budget
        self.features=text_features;self.axes=np.asarray(axis_values,dtype=float);self.observed=np.asarray(observed,bool)
        if self.axes.shape!=self.observed.shape or self.axes.shape[1]!=4:
            raise ProtocolViolation('Four MBTI axes and separate masks required')
        self.signature={'features':getattr(text_features,'signature',array_hash(text_features) if isinstance(text_features,np.ndarray) else str(text_features)),
                        'axes_sha256':array_hash(self.axes),'mask_sha256':array_hash(self.observed)}

    def _features(self,fit,valid):
        if hasattr(self.features,'fold_features'):
            A,B,proof=self.features.fold_features(fit,valid)
            return A,B,proof
        transform=LocalTransform().fit(np.asarray(self.features)[fit])
        return transform.transform(np.asarray(self.features)[fit]),transform.transform(np.asarray(self.features)[valid]),{'fit_features_sha256':transform.fit_features_hash}

    def _predict_fixed(self,fit,valid,alpha):
        A,B,proof=self._features(fit,valid);prediction=np.zeros((len(valid),4));available=np.zeros(4,bool)
        for axis in range(4):
            mask=self.observed[fit,axis]
            if not mask.any():continue
            if self.budget is not None:self.budget.charge(fits=1)
            # sklearn Ridge supports signed continuous auxiliary axes without clipping.
            estimator=Ridge(alpha=alpha,solver='lsqr').fit(A[mask],self.axes[fit,axis][mask])
            prediction[:,axis]=np.clip(estimator.predict(B),-1,1);available[axis]=True
        return prediction,available,proof

    def _selected_predict(self,fit,valid,seed):
        alphas=(.01,.1,1.);design=np.zeros((len(fit),3,4))
        for meta,(inside,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(fit)):
            for i,alpha in enumerate(alphas):design[heldout,i]=self._predict_fixed(fit[inside],fit[heldout],alpha)[0]
        mask=self.observed[fit];scores=[]
        for i in range(3):
            squared=np.where(mask,(design[:,i]-self.axes[fit])**2,0)
            scores.append(float(squared.sum()/max(mask.sum(),1)))
        selected=int(np.argmin(scores))
        prediction,available,proof=self._predict_fixed(fit,valid,alphas[selected])
        return prediction,available,{'auxiliary_train_ids':fit.tolist(),'alpha':alphas[selected],**proof}

    def fold_features(self,fit,valid):
        fit,valid=np.asarray(fit,dtype=int),np.asarray(valid,dtype=int)
        if np.intersect1d(fit,valid).size:raise ProtocolViolation('Auxiliary fit/predict author overlap')
        if len(fit)<5:raise ProtocolViolation('Insufficient authors for nested auxiliary crossfit')
        train=np.zeros((len(fit),8));provenance=[]
        seed=20261125
        for meta,(inside,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(fit)):
            values,available,proof=self._selected_predict(fit[inside],fit[heldout],seed+1000+meta+1)
            train[heldout,:4]=values;train[heldout,4:]=available;provenance.append(proof)
        values,available,proof=self._selected_predict(fit,valid,seed)
        evaluation=np.c_[values,np.broadcast_to(available,values.shape)]
        # Scaling belongs to this train context, never a global auxiliary matrix.
        scaler=StandardScaler().fit(train)
        return sparse.csr_matrix(scaler.transform(train)),sparse.csr_matrix(scaler.transform(evaluation)),{
            'auxiliary_crossfit':provenance,'auxiliary_final':proof,'fit_ids':fit.tolist()}
