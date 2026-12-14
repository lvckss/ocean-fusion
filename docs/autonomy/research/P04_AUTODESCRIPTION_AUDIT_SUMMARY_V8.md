# P04: resumen compacto y listado verificable de los300 votos

Se conserva el vetoV7. Un recuento programático de su JSON confirma300 archivos,150 por revisor. El listado completo pasa a un sidecar con hash, como el certificado de corpus existente; se conservan explícitamente todos los recuentos reales y la confianza. No cambia ninguna revisión, muestra ni condición científica.

```autonomy
{
  "enabled": true,
  "max_seconds": 3600,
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
    "docs/autonomy/research/AUDIT_POLICY.md",
    "experiments/research/jobs/autodesc_audit_summary.py",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/audit.json",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/annotations.csv",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/samples.csv",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/qwen3-a/*.json",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/qwen25-b/*.json",
    "experiments/results/research_bigfive_v1/autodescription_audit_v6/manifest.json",
    "experiments/results/research_bigfive_v1/autodescription_audit_summary_v7/audit_summary.json",
    "docs/autonomy/research/revisions/20261212_recovery/P04_audit_summary_v8/actual_v7_count_diagnosis.json"
  ],
  "tasks": [
    {
      "id": "p04-autodescription-summary",
      "criterion": "Verify and expose all actual original 300 blinded model votes on the same150 training samples, exactly150 per pinned reviewer, their confidence/supported/uncertain counts,124 agreements,26 disagreements,134 doubtful and16 favorable consensus. Existing audit verifier checks every original source/body/proposal/prompt/model/output/callback hash. Preserve original threshold0.0 strictly as descriptive audit completion; it certifies no psychological validity. Confidence is model self-report, not calibrated/human validation. Keep original failed native report and all raw votes unchanged; regenerate zero reviews, models or predictions. No human, target labels, test text or other-review visibility. Existing supervisor and cumulative CPU P08 resources. This is completion of the already required evidence summary, not a new scientific gate or P04 predictive completion. All downstream individual/complementarity comparisons remain required. Actual code verifies exactly300 response files,150 per reviewer. The exhaustive mapping is a separately hashed verified_responses.json sidecar, matching the existing corpus-certificate format. Keep confidence/decision counts and all actual totals in the compact evidence JSON. Original V7 native veto miscounted its inline mapping; retained Python diagnosis independently counts its300 entries and150 per reviewer. No omitted votes or changed samples, no scientific threshold change.",
      "command": [
        "{python}",
        "-c",
        "import json,sys\nfrom collections import Counter\nfrom pathlib import Path\nfrom experiments.autonomy.run import atomic,check_frozen\nfrom experiments.research.jobs.autodesc_audit_summary import actual_summary\nfrom experiments.research.protocol import Budget,file_hash,ProtocolViolation\nout=Path(sys.argv[1]).resolve();action=sys.argv[2]\ncheck_frozen(json.loads((out/'manifest.json').read_text()))\nwith Budget(out.parent,phase='P08').measured('cpu'):\n    proof=actual_summary(out.parent)\nhashes=proof.pop('actual_response_hashes');counts=dict(Counter(Path(k).parent.name for k in hashes))\nif len(hashes)!=300 or counts!={'qwen3-a':150,'qwen25-b':150}:raise ProtocolViolation('Actual300 responsefiles required')\nsidecar=out/'verified_responses.json'\nif action=='run':atomic(sidecar,hashes)\nif json.loads(sidecar.read_text())!=hashes:raise ProtocolViolation('Original response file list changed')\nproof.update(actual_response_files_verified=len(hashes),actual_response_files_per_reviewer=counts,verified_responses_file='verified_responses.json',verified_responses_sha256=file_hash(sidecar),native_v7_counting_error_documented=True,original_v7_evidence_sha256=file_hash(out.parent/'autodescription_audit_summary_v7/audit_summary.json'))\nif action=='run':atomic(out/'audit_summary.json',proof)\nelif json.loads((out/'audit_summary.json').read_text())!=proof:raise ProtocolViolation('Actual compact audit summary changed')\nprint(json.dumps(proof))\n",
        "{run}",
        "run"
      ],
      "verify": [
        "{python}",
        "-c",
        "import json,sys\nfrom collections import Counter\nfrom pathlib import Path\nfrom experiments.autonomy.run import atomic,check_frozen\nfrom experiments.research.jobs.autodesc_audit_summary import actual_summary\nfrom experiments.research.protocol import Budget,file_hash,ProtocolViolation\nout=Path(sys.argv[1]).resolve();action=sys.argv[2]\ncheck_frozen(json.loads((out/'manifest.json').read_text()))\nwith Budget(out.parent,phase='P08').measured('cpu'):\n    proof=actual_summary(out.parent)\nhashes=proof.pop('actual_response_hashes');counts=dict(Counter(Path(k).parent.name for k in hashes))\nif len(hashes)!=300 or counts!={'qwen3-a':150,'qwen25-b':150}:raise ProtocolViolation('Actual300 responsefiles required')\nsidecar=out/'verified_responses.json'\nif action=='run':atomic(sidecar,hashes)\nif json.loads(sidecar.read_text())!=hashes:raise ProtocolViolation('Original response file list changed')\nproof.update(actual_response_files_verified=len(hashes),actual_response_files_per_reviewer=counts,verified_responses_file='verified_responses.json',verified_responses_sha256=file_hash(sidecar),native_v7_counting_error_documented=True,original_v7_evidence_sha256=file_hash(out.parent/'autodescription_audit_summary_v7/audit_summary.json'))\nif action=='run':atomic(out/'audit_summary.json',proof)\nelif json.loads((out/'audit_summary.json').read_text())!=proof:raise ProtocolViolation('Actual compact audit summary changed')\nprint(json.dumps(proof))\n",
        "{run}",
        "verify"
      ],
      "evidence": "audit_summary.json",
      "timeout": 1200,
      "attempts": 1
    }
  ]
}
```
