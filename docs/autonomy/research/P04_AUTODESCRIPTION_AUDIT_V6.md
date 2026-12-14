# Auditoría P04 original,150 muestras y300 votos

Preparada; no ejecutar mientras exista otro trabajo GPU. Umbral original0.0,
consenso descriptivo y casos dudosos, ninguna validación humana o psicológica.
No completa P04 por sí sola.

```autonomy
{
  "enabled": true,
  "max_seconds": 14400,
  "max_codex_calls": 2,
  "codex_timeout": 600,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/inference/teacher.py",
    "experiments/research/generation.py",
    "experiments/research/structured.py",
    "experiments/research/contexts.py",
    "experiments/research/selection.py",
    "experiments/research/questionnaires.py",
    "experiments/research/protocol.py",
    "experiments/research/diagnostics/questionnaire_pilot.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "data/models/research/qwen3_1_7b/source.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/inputs/authors.csv",
    "experiments/results/research_bigfive_v1/inputs/*-60.json",
    "experiments/results/research_bigfive_v1/inputs/ipip50.json",
    "experiments/research/inference/teacher_roster.py",
    "experiments/research/jobs/q1_bfi2.py",
    "bigfive/post_embeddings.py",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/change.json",
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json",
    "experiments/research/audits.py",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/samples.csv",
    "docs/autonomy/research/revisions/20261212_recovery/P04_exact_integration_v6/audit_sample_preparation.json",
    "data/models/research/qwen25_1_5b/source.json",
    "docs/autonomy/research/AUDIT_POLICY.md"
  ],
  "tasks": [
    {
      "id": "p04-autodescription-audit",
      "criterion": "Execute original plannedP04 source audit:150 deterministic originaltraining-only samples,300 actualblindvotes from the same2pinnedlocal models and fixedprompts. Preserve original0.0 P04 threshold (this does not certify psychological support); report all agreement/disagreement/doubtful/confidence and actual verification results. No human validation, target labels, testtext or other reviewer outputs. Source/body/proposal/model/prompt/cache/callback signatures unchanged. No newpostembeddings or regressors. All predictive andcomplementarity phases remainrequired; this is only their source audit. Existing supervisor and cumulativeGPU/CPU budgets; never start while anotherGPUjoblive. Preserve negativeconsensus and limitations.",
      "command": [
        "{python}",
        "-c",
        "import csv,json,sys\nfrom pathlib import Path\nfrom experiments.autonomy.run import check_frozen,atomic\nfrom experiments.research.audits import audit_samples,verify\nfrom experiments.research.protocol import file_hash,ProtocolViolation\nout=Path(sys.argv[1]).resolve();check_frozen(json.loads((out/'manifest.json').read_text()))\nwith (out/'samples.csv').open() as stream:samples=list(csv.DictReader(stream))\nif len(samples)!=150:raise ProtocolViolation('Original150 P04 samples required')\nif not (out/'audit.json').exists():audit_samples(samples,out,out.parent,'autodescription',0.)\nactual=verify(out,out.parent);proof=json.loads((out/'audit.json').read_text())\nif proof['samples']!=150 or proof['quality_threshold']!=0.:raise ProtocolViolation('Original P04 audit changed')\nproof['actual_verification_summary']={**actual,'actual_required_reviews':300,'all_original150_training_samples_verified':True,'sample_csv_sha256':file_hash(out/'samples.csv'),'original_threshold_preserved':0.,'LLM_consensus_not_human_accuracy':True,'no_predictive_model_trained':True}\natomic(out/'audit.json',proof)\nprint(json.dumps(proof['actual_verification_summary']))\n",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.audits",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "audit.json",
      "timeout": 14000,
      "attempts": 1
    }
  ]
}
```
