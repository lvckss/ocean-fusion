# IPIP-50 test: espera global y cómputo P09

V8 conserva el método V7. La espera GPU se contabiliza globalmente; la generación y verificación siguen contabilizándose en P09. Se conserva todo el gasto previo y las mismas asignaciones. No se modifican fuentes activas, generador ni evaluación.

```autonomy
{
  "enabled": true,
  "max_seconds": 43200,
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
    "experiments/research/inference/inventories.py",
    "experiments/research/inference/tests/test_inventory_inference.py",
    "docs/autonomy/research/revisions/20261212_recovery/remaining_inventories_v6/actual_pilot_schema.json",
    "experiments/research/jobs/rome_bfi2.py",
    "experiments/research/rome/model.py",
    "experiments/research/rome/cv.py",
    "experiments/research/rome/training.py",
    "experiments/results/research_bigfive_v1/teacher_rome_mbti60_train_v7/attempts/teacher-inventory-01/worker.json"
  ],
  "tasks": [
    {
      "id": "teacher-inventory",
      "criterion": "Generate and actually verify all original 323 test authors for ipip50 from the same existing supervisor-accepted BFI2 contexts and original C0 bodies. No new post selection or embeddings. Official inventory-specific count, Likert range, IDs and masks; zero valid for MBTI, nullable abstentions distinct from missing authors. Same pinned local Qwen3, greedySDPA,batch4,left padding,bfloat/float precision,4096 prompt/1024 output caps as BFI2. Check exact original bodies/offsets/owner and actual per-author pinned model/prompt/backend/decoder/response-file signatures before acceptance. Generator accepts no target labels; no train/validation/test labels read. Exact full required author roster, no scope reduction or fabricated rows. Reuse compatible cached responses only. Export actual provenance verification outcomes, every author/file hash, full hashed response sidecar and synchronized measured generation time/tokens/VRAM. Independent classifier/regressor nested comparison and the double LLM semantic-support audit remain required later; generation alone is neither Q1, a predictive result nor psychometric/human validation. Keep original cumulative budgets and technical/schema/memory stops. No economic spending, new infrastructure, human dependency or external OOF optimization. Original32 train pilot contexts checked for schema caps only; no claim that this replaces actual LLM outputs or their support-quality audit. Technical failure is retained, and other independent phases continue through the existing agent/supervisor. Resource serialization only: reuse existing wait_for_gpu behind actual whole ROME-MBTI60 training worker, including generation and verifier; predecessor scientific success is not required for independent generation after GPU is free. Both training rosters precede test generation; all77nested numerical comparison can proceed independently without these test responses. No test target labels or fitted test statistics are read. Original generation code, batches, prompts, model, method and all scope remain unchanged. Resource accounting revision V8: idle wait uses Budget(study) WITHOUT phase, so every waiting second still charges the original GLOBAL active_wall limit, not a phase compute allocation. Inventory run continues original Budget(phase=P09) CPU/GPU/activewall accounting. ALL earlier global and P09 charges remain intact; no cap, date or spent value is reset, reduced or raised. Previous V7 waiting-only worker was stopped via existing supervisor/worker SIGTERM before any generation; history and its technical receipt remain. Same pinned model/prompt/batch/decoder/source/scope/test-label protection; no scientific changes.",
      "command": [
        "{python}",
        "-c",
        "import json,sys\nfrom pathlib import Path\nfrom experiments.research.jobs.rome_bfi2 import wait_for_gpu\nfrom experiments.research.inference.inventories import run\nfrom experiments.research.protocol import Budget\nout=Path(sys.argv[1]).resolve()\nwait_for_gpu(out,(1866350, ['9e024d10-4eb5-440f-9cf9-808e43f06ef1', '3391511']),Budget(out.parent))\nproof=run(out,'ipip50','test')\nprint(json.dumps({'complete':proof['complete'],'scope':'original_ipip50_test_generation'}))\n",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.inference.inventories",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "generation.json",
      "timeout": 42500,
      "attempts": 1
    }
  ]
}
```
