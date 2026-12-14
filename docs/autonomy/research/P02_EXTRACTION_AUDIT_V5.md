# Auditoría MBTI existente, adelantada al siguiente hueco GPU

Se ejecuta la auditoría prevista de200 muestras de train, con ambos LLMs
y sin etiquetas Big Five. Su resultado no es validación humana ni aceptación
de P02 entero. Un resultado negativo conserva el umbral original y todas
las discrepancias. No cambian métodos, folds, máscaras o fuentes.

```autonomy
{
  "enabled": true,
  "max_seconds": 14400,
  "max_codex_calls": 2,
  "codex_timeout": 180,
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
    "experiments/research/audits.py",
    "experiments/research/pipeline.py",
    "experiments/research/features.py",
    "data/processed_v3/manifest.json",
    "data/models/research/qwen3_1_7b/source.json",
    "data/models/research/qwen25_1_5b/source.json"
  ],
  "tasks": [
    {
      "id": "p02-extraction-audit",
      "criterion": "Complete the existing planned P02 audit of exactly200 deterministic original TRAIN-only MBTI extraction samples, both independent pinned LLM checkpoints and contexts (400 actual votes). Original threshold0.9 and existing audited prompts unchanged; report precision, agreement/disagreements and doubtful cases honestly. A valid quality_passed=false is a negative scientific outcome and must be retained, not raised to true or replaced by human intervention. Preserve source text SHA, exact sample/proposal provenance, real model response signatures/callbacks, pinned assets and no shared reviewer outputs. This is automatic exploratory source-quality review, never human validation or complete P02 predictive acceptance. No Big Five label reader and no test text; use label-free author roster and existing sample_matches. Existing verifier must recompute decisions/hashes from actual output files. No purchases or new supervisor. Run only after current teacher GPU process is terminal, before next teacher chunk, keeping gpu_processes_max1 and accumulated resource ledger. Results can be reused by formal P02 only if its sample/body/proposal/prompt/model hashes match exactly. Export verification_summary from the actual completed verifier and response files:200 original train samples,400 decisions,200 files per reviewer, positive minimum grammar callback counts, recomputed sample/model/prompt/response hashes, blind independent contexts and matched original C0 SHA. No label reader or test text. Do not infer these checks solely from exit status.",
      "command": [
        "{python}",
        "-c",
        "import json,sys\nfrom pathlib import Path\nfrom experiments.research.protocol import ROOT,file_hash\nfrom experiments.autonomy.run import atomic\nfrom experiments.research.diagnostics.questionnaire_pilot import authors\nfrom experiments.research.pipeline import sample_matches,write_samples\nfrom experiments.research.audits import audit_samples,verify\noutput=Path(sys.argv[1]).resolve();study=output.parent\nroster,_=authors();train={row['username'] for row in roster if row['split']=='train'}\nbinding=json.loads((study/'features/C0/binding.json').read_text())\nif file_hash(ROOT/'data/processed_v3/posts_clean.csv')!=binding['posts']:raise RuntimeError('Original C0 source changed')\nsamples=sample_matches(ROOT/'data/processed_v3/posts_clean.csv',train,'mbti',200)\nwrite_samples(output/'samples.csv',samples)\nif not (output/'audit.json').exists():audit_samples(samples,output,study,'mbti',.9)\nchecked=verify(output,study)\nproof=json.loads((output/'audit.json').read_text());counts={};minimum={}\nfor model in proof['models']:\n records=[json.loads(path.read_text()) for path in (output/model).glob('*.json')]\n records=[v for v in records if 'signature' in v and 'cost' in v]\n counts[model]=len(records);minimum[model]=min(v['cost']['structured_callback_calls'] for v in records)\n if counts[model]!=len(samples) or minimum[model]<=0:raise RuntimeError('Incomplete real reviewer calls')\nproof['verification_summary']={'actual_existing_verifier_passed':checked['verified'],'original_training_samples':len(samples),'actual_decisions':sum(counts.values()),'actual_response_files_per_reviewer':counts,'minimum_positive_grammar_callbacks_per_reviewer':minimum,'source_sample_hashes_and_model_prompt_response_signatures_recomputed':True,'independent_context_and_other_review_invisibility_checked':True,'all_samples_train_only_from_label_free_roster':True,'original_C0_corpus_SHA_matched':True,'BigFive_labels_read':False,'test_text_used':False,'human_validation':False}\natomic(output/'audit.json',proof)\nprint(json.dumps(checked))\n",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.audits",
        "verify",
        "--output",
        "{run}",
        "--study",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1"
      ],
      "evidence": "audit.json",
      "timeout": 10800,
      "attempts": 1
    }
  ]
}
```
