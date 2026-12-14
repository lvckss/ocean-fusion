"""Scope-level feasibility of the allowed fixed-candidate calibration alternative.

This is a label-flow specification and cost projection, not a new learner or
an execution certificate. No model is fitted and no real target is accessed.
"""
import json
from pathlib import Path
from sklearn.model_selection import KFold
import numpy as np
from bigfive.corpus import assign_folds
from experiments.research.protocol import ROOT,Budget,digest,file_hash
from experiments.autonomy.run import atomic
from experiments.research.verify import remaining


def scopes():
    groups={};promotion_checks=[];outer=assign_folds(1288)
    for fold in [0,1,2,3,4,'final']:
        fit=np.arange(1288) if fold=='final' else np.flatnonzero(outer!=fold)
        valid=np.arange(1288,1611) if fold=='final' else np.flatnonzero(outer==fold)
        seed=20271125 if fold=='final' else 20261125+fold+1
        def fixed_calibration(train,local_seed):
            for inside,heldout in KFold(3,shuffle=True,random_state=local_seed).split(train):
                train_ids=train[inside];heldout_ids=train[heldout]
                assert not set(train_ids)&set(heldout_ids)
                assert not set(train_ids)&set(valid)
                groups[digest({'fit':train_ids.tolist()})]=train_ids.tolist()
        # Promotion must use complete predictions whose config/weight learner
        # never receives that meta-validation fold's targets or fitted text.
        for i,(inside,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(fit)):
            meta_train=fit[inside];meta_valid=fit[heldout]
            fixed_calibration(meta_train,seed+1000+i+1)
            learned_config_and_weights_labels=set(map(int,meta_train))
            assert not learned_config_and_weights_labels&set(meta_valid)
            assert not learned_config_and_weights_labels&set(valid)
            promotion_checks.append({'outer':fold,'meta':i,'training_authors':len(meta_train),
                                     'promotion_authors':len(meta_valid),'heldout_labels_seen':False})
        # Final within-context config/weight fit uses its own calibration, then
        # selected candidate refits. Those refits are excluded from this count.
        fixed_calibration(fit,seed)
    return groups,promotion_checks


def main():
    study=ROOT/'experiments/results/research_bigfive_v1';out=study/'feasibility'
    with Budget(study,phase='P00').measured('cpu'):
        groups,checks=scopes()
        # Optimistic costs: no new fits at all for P01/P02/P05/P08, no baseline,
        # F0, ablations, final selected refits, R0 or coverage controls. Original
        # seven-alpha Ridge and config-level fit-equivalent units stay intact.
        minimum_structural={
          'P03':{'fit_equivalents_per_scope':84,'basis':'36 F1 plus 48 RBF cases; identical zero-style gamma cases shared'},
          'P04':{'fit_equivalents_per_scope':50,'basis':'21 autodescription Ridge, 14 selected/matched TFIDF, 14 style RBF, 1 HistGB; volume/auxiliary/extra CatBoost excluded'},
          'P06':{'fit_equivalents_per_scope':33,'basis':'S1/S2/S3 each 7 Ridge + 2 MLP configs each early stop/refit; S0 assumed reusable'},
          'P07':{'fit_equivalents_per_scope':126,'basis':'6 selectors x (LUAR, MPNet, TFIDF) x 7 alphas; all R0 excluded'},
          'P09a':{'fit_equivalents_per_scope':77,'basis':'55 direct-response and 22 matched-LUAR fixed configurations'},
          'P09b':{'fit_equivalents_per_scope':38,'basis':'Optimistically share all Q3-P with Q3, all trunk controls with old models, one fixed pretraining LR: 3 architectures x 2 pretrain fits + 16 distinct Detect configs x 2 fits'}
        }
        count=len(groups);total=sum(p['fit_equivalents_per_scope'] for p in minimum_structural.values())*count
        # This scenario assumes the real, not-yet-materialized Q1 inputs permit
        # exact equivalence across all inventories/forms. It is not evidence
        # that these aliases actually exist or are methodologically compatible.
        degenerate=(sum(p['fit_equivalents_per_scope'] for p in minimum_structural.values())-77+20)*count
        report={'complete':True,'scope':'unimplemented_alternative_label_flow_and_cost_projection',
          'real_targets_accessed':False,'models_trained':0,'scientific_resume_authorized':False,
          'fixed_candidate_calibration_subfolds':3,'promotion_subfolds':3,'outer_evaluation_folds':5,
          'final_all_train_refit_scope_additionally_required':True,'independent_fixed_fit_scopes':count,
          'scope_keys_sha256':digest(sorted(groups)),'promotion_scope_checks':checks,
          'promotion_error_uses_weight_training_rows':False,'fit_count_unit_changed':False,
          'optimistic_structural_case':minimum_structural,'total_if_input_views_are_distinct':total,
          'extreme_Q1_equivalence_scenario_total':degenerate,
          'input_equivalence_scenarios_are_not_verified_artifact_compatibility':True,
          'all_other_stages_and_refits_optimistically_excluded':True,
          'initial_global_fit_limit':25000,'remaining':remaining(study),
          'source_sha256':file_hash(__file__),
          'conclusion':'Candidate-fixed calibration can preserve independent promotion scopes, but a full-study fit certificate is still absent. Even optimistic structural projections exceed the cap; no shortcut or restart authorized.'}
        atomic(out/'fixed_candidate_scope_costs.json',report)
    print(json.dumps({key:report[key] for key in ('independent_fixed_fit_scopes','total_if_input_views_are_distinct','extreme_Q1_equivalence_scenario_total','scientific_resume_authorized')}))

if __name__=='__main__':main()
