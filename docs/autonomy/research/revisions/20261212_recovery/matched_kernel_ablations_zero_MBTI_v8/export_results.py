"""One-off descriptive export of all accepted all37zero-M4blockablations; no model selection/fitting."""
import csv
import io
import json
from pathlib import Path
import shutil
import time

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.autonomy.run import atomic
from experiments.research.protocol import ROOT, Budget, file_hash, validate_dataset


s = ROOT / 'experiments/results/research_bigfive_v1'
run = s / 'matched_kernel_ablations_zero_mbti_v8'
revision = Path(__file__).parent / 'export'
revision.mkdir(exist_ok=True)
proof = json.loads((run / 'ablations_zero_mbti.json').read_text())
accepted = json.loads((run / 'state.json').read_text())['done']['matched-zero-mbti-ablations']
assert proof['complete'] and accepted['evidence_sha256'] == file_hash(run / 'ablations_zero_mbti.json')
assert len(proof['experiments']) == 37
data = validate_dataset(); y = data['y']; mask = np.isfinite(y)
names = list(proof['experiments'])
predictions = []
records = []
for name in names:
    rec = proof['experiments'][name]
    p = run / rec['directory'] / 'sealed_predictions.npy'
    assert file_hash(p) == rec['predictions_sha256']
    assert file_hash(run / rec['directory'] / 'fit_receipts.json') == rec['fit_receipts_sha256']
    predictions.append(np.load(p))
    path = run / 'reports/matched-kernel-ablations-zero-M4' / (name + '.json')
    report = json.loads(path.read_text())
    assert not report['used_for_selection'] and not report['test_labels_used']
    records.append(dict(run=run.name, source_report=str(path.relative_to(ROOT)),
        sha256=file_hash(path), task_native_accepted=True, **report))
experiment_names=list(names)
reference=s/'matched_kernel_zero_mbti_v8'
reference_proof=json.loads((reference/'kernels_zero_mbti.json').read_text())
reference_accepted=json.loads((reference/'state.json').read_text())['done']['matched-kernel-late-zero-mbti']
assert reference_accepted['evidence_sha256']==file_hash(reference/'kernels_zero_mbti.json')==proof['full_reference']['evidence_sha256']
assert proof['input_quality_dependency']==reference_proof['input_quality_dependency']
for family in ('F1-F2-selector','F0-global','F0-trait'):
    for prefix,suffix in (('',''),('base+','-global'),('base+','-trait')):
        name=prefix+family+suffix;rec=reference_proof['experiments'][name]
        path=reference/rec['directory']/'sealed_predictions.npy'
        assert file_hash(path)==rec['predictions_sha256']
        names.append('full-reference/'+name);predictions.append(np.load(path))
before = {}
for name in ('scientific_results_v5.csv', 'predictive_results_v4.json', 'live_scientific_v5.json'):
    p = s / name; before[name] = file_hash(p)
    destination = revision / name
    if not destination.exists():
        shutil.copy2(p, destination)
with Budget(s, phase='P03').measured('cpu'), threadpool_limits(limits=4):
    rng = np.random.default_rng(20261125)
    # Shared author resampling for every contrast, preserving all label masks.
    errors = np.where(mask[None], (np.asarray(predictions) - np.nan_to_num(y)[None])**2, 0.)
    boot = []
    for first in range(0, 2000, 100):
        draws = rng.integers(0, len(y), size=(100, len(y)))
        counts = np.asarray([np.bincount(row, minlength=len(y)) for row in draws])
        total = counts @ errors.transpose(1, 0, 2).reshape(len(y), -1)
        denom = counts @ mask
        boot.append(np.sqrt(total.reshape(100, len(names), 5) / denom[:, None]).mean(2))
    boot = np.concatenate(boot)
baseline = names.index('base')
comparisons = {}
for j, name in enumerate(experiment_names):
    if j == baseline:
        continue
    rec = proof['experiments'][name]
    comparisons[name] = dict(RMSE_medio=rec['metrics']['RMSE_medio'],
        difference_from_base=rec['metrics']['RMSE_medio'] - proof['experiments']['base']['metrics']['RMSE_medio'],
        paired_author_bootstrap_CI95_base=np.quantile(boot[:, j] - boot[:, baseline], [.025, .975]).tolist(),
        predictions_sha256=rec['predictions_sha256'])
uncertainty = s / 'kernel_ablations_zero_M4_paired_uncertainty_v8.json'
control_pairs={}
for block in ('words','chars','style','mbti'):
    for family,full in (('kernel','F1-F2-selector'),('late-global','F0-global'),('late-trait','F0-trait')):
        for prefix,suffix in (('',''),('base+','-global'),('base+','-trait')):
            name=prefix+family+'-without-'+block+suffix
            control='full-reference/'+prefix+full+suffix
            control_pairs[name+' vs '+control]=(name,control)
    for late_mode in ('global','trait'):
        for prefix,suffix in (('',''),('base+','-global'),('base+','-trait')):
            name=prefix+'kernel-without-'+block+suffix
            control=prefix+'late-'+late_mode+'-without-'+block+suffix
            control_pairs[name+' vs '+control]=(name,control)
assert len(control_pairs)==60
controls={}
def model_metric(name):
    if name.startswith('full-reference/'):
        return reference_proof['experiments'][name[len('full-reference/'):]]['metrics']['RMSE_medio']
    return proof['experiments'][name]['metrics']['RMSE_medio']
for key,(name,control) in control_pairs.items():
    j,k=names.index(name),names.index(control)
    controls[key]=dict(procedure=name,control=control,
        difference=model_metric(name)-model_metric(control),
        paired_author_bootstrap_CI95=np.quantile(boot[:,j]-boot[:,k],[.025,.975]).tolist(),
        causal_effect_identified=False)
atomic(s/'kernel_ablations_zero_M4_controls_uncertainty_v8.json',dict(created=time.time(),seed=20261125,author_draws=2000,
    scope='conditional_fixed_OOF_exploratory_not_refit_multiplicity_or_adaptivity_adjusted',comparisons=controls))
atomic(uncertainty, dict(created=time.time(), seed=20261125, author_draws=2000,
    scope='conditional_on_fixed_OOF_not_full_refit_confirmatory_or_multiplicity_adjusted',
    all36_contrasts_retained=True, comparisons=comparisons))
aggregate = json.loads((s / 'predictive_results_v4.json').read_text())
existing = {r['source_report'] for r in aggregate['results']}
aggregate['results'].extend(r for r in records if r['source_report'] not in existing)
aggregate['updated'] = time.time()
atomic(s / 'predictive_results_v4.json', aggregate)
live = json.loads((s / 'live_scientific_v5.json').read_text())
live['predictive_reports'] = aggregate['results']; live['time'] = time.time()
live['zero_M4_Kernel_Late_all37_ablations_native_accepted'] = True
atomic(s / 'live_scientific_v5.json', live)
with (s / 'scientific_results_v5.csv').open() as stream:
    reader = csv.DictReader(stream); fields = reader.fieldnames; rows = list(reader)
existing = {r['source_report'] for r in rows}
for r in records:
    if r['source_report'] in existing:
        continue
    m = r['metrics']
    row = {k: r[k] for k in ('run','phase','experiment','task_native_accepted','outer_folds','inner_folds','test_labels_used','source_report')}
    row.update(RMSE_medio=m['RMSE_medio'], RMSE_global=m['RMSE_global'],
               external_scores_used_for_selection=False, report_sha256=r['sha256'])
    row.update({'RMSE_' + trait: value for trait, value in m['por_rasgo'].items()})
    rows.append(row)
buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=fields)
writer.writeheader(); writer.writerows(rows)
(s / 'scientific_results_v5.csv').write_text(buffer.getvalue())
atomic(revision / 'change.json', dict(created=time.time(), before=before,
    after={name: file_hash(s / name) for name in before}, actual_native_accepted_reports=len(records),
    aggregate_rows=len(rows), versions_not_independent_replications=True,
    conditional_paired_uncertainty_sha256=file_hash(uncertainty),
    model_selection_performed=False, new_regressor_fits=0,
    script_sha256=file_hash(__file__)))
print(json.dumps(dict(exported_reports=len(records), aggregate_rows=len(rows), base_contrasts=len(comparisons), controls=len(controls)), indent=2))
