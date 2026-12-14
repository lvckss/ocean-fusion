"""Select an encoder's architecture and hyperparameters on one inner search.

Fixed-candidate calibrations already exclude each row from fitting. Fusion
still crossfits this WHOLE selected procedure and repeats selection inside
each meta-training scope. This is a declared procedure variant, not numerical
equivalence to the historical extra architecture-selection CV layer.
"""
import numpy as np
from sklearn.model_selection import KFold

from bigfive.models import rmse_by_trait
from experiments.research.composition import cached
from experiments.research.protocol import ProtocolViolation,array_hash,digest,file_hash


class JointEncoderSearch:
    def __init__(self,procedures,cache):
        self.procedures=list(procedures);self.cache=cache
        if not self.procedures or len({p.identity for p in self.procedures})!=len(self.procedures):
            raise ProtocolViolation('Distinct original encoder procedures required')
        self.identity=digest(dict(kind='joint_fixed_candidate_architecture_hyperparameter_search_v1',
            branches=[p.identity for p in self.procedures],inner_folds=3,
            source_sha256=file_hash(__file__),external_scores_used=False))

    def predict(self,targets,valid,seed):
        targets.assert_predict(valid)
        key=digest(dict(procedure=self.identity,**targets.audit(),valid=list(map(int,valid)),seed=int(seed)))
        def build():
            assignment=np.full(len(targets.ids),-1,dtype=int)
            for fold,(_,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(targets.ids)):
                assignment[heldout]=fold
            records=[];scores=[];provenance=[]
            for procedure in self.procedures:
                # This call selects/refits only inside targets; no additional
                # outer validation labels exist in this learner interface.
                result=procedure.predict(targets,valid,seed)
                D=np.asarray(result['fixed_candidate_calibration'])
                if D.ndim!=3 or D.shape[0]!=len(targets.ids) or D.shape[2]!=5 or not np.isfinite(D).all():
                    raise ProtocolViolation('Original inner fixed-candidate calibration missing or invalid')
                if not np.array_equal(result['meta_folds'],assignment) or result['fit_audit']!=targets.audit():
                    raise ProtocolViolation('Architecture calibrations have different training folds/labels')
                raw=np.asarray([rmse_by_trait(targets.values,D[:,j]) for j in range(D.shape[1])])
                selected=np.asarray(result['selected'])
                if selected.ndim==0:
                    index=int(selected)
                    if index!=int(raw.mean(1).argmin()):
                        raise ProtocolViolation('Neural hyperparameter was not selected from original inner CV')
                    calibration=D[:,index]
                elif selected.shape==(5,):
                    if not np.array_equal(selected,raw.argmin(0)):
                        raise ProtocolViolation('Ridge alphas were not selected from original per-trait inner CV')
                    calibration=D[np.arange(len(targets.ids))[:,None],selected[None,:],np.arange(5)[None,:]]
                else:
                    raise ProtocolViolation('Unexpected original hyperparameter selection shape')
                score=float(rmse_by_trait(targets.values,calibration).mean())
                scores.append(score);records.append(result)
                provenance.append(dict(procedure=procedure.identity,fixed_candidates=D.shape[1],
                    selected=result['selected'],fixed_calibration_sha256=array_hash(D),
                    selected_calibration_sha256=array_hash(calibration)))
            chosen=int(np.argmin(scores))
            return {**records[chosen], 'architecture_selected':chosen,
                'architecture_inner_scores':scores,'architecture_calibration_provenance':provenance,
                'architecture_procedure_identity':self.identity,
                'architecture_validation_ids':list(map(int,valid)), 'architecture_seed':int(seed),
                'architecture_selection_scope':'joint_original_three_inner_fixed_candidate_search',
                'no_extra_architecture_validation_layer':True,
                'full_fusion_branch_reselection_still_required':True}
        return cached(self.cache,key,build)
