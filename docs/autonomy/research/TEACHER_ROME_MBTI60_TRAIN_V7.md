# ROME-MBTI60 train tras IPIP50

Contrato V7. Método original V6 y espera de recurso ya existente, sin infraestructura nueva. Espera al worker IPIP50 real completo, generación y verificador; no depende del éxito científico del predecesor. Conserva los 1288 autores train, prompts, gramática, rangos y modelos originales. No utiliza tipos MBTI verdaderos ni etiquetas Big Five. Comparación predictiva y auditoría psicológica posteriores siguen pendientes.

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
    "experiments/results/research_bigfive_v1/teacher_ipip50_train_v7/attempts/teacher-inventory-01/worker.json"
  ],
  "tasks": [
    {
      "id": "teacher-inventory",
      "criterion": "Generate and actually verify all original 1288 training authors for rome-mbti60 from the same existing supervisor-accepted BFI2 contexts and original C0 bodies. No new post selection or embeddings. Official inventory-specific count, Likert range, IDs and masks; zero valid for MBTI, nullable abstentions distinct from missing authors. Same pinned local Qwen3, greedySDPA,batch4,left padding,bfloat/float precision,4096 prompt/1024 output caps as BFI2. Check exact original bodies/offsets/owner and actual per-author pinned model/prompt/backend/decoder/response-file signatures before acceptance. Generator accepts no target labels; no train/validation/test labels read. Exact full required author roster, no scope reduction or fabricated rows. Reuse compatible cached responses only. Export actual provenance verification outcomes, every author/file hash, full hashed response sidecar and synchronized measured generation time/tokens/VRAM. Independent classifier/regressor nested comparison and the double LLM semantic-support audit remain required later; generation alone is neither Q1, a predictive result nor psychometric/human validation. Keep original cumulative budgets and technical/schema/memory stops. No economic spending, new infrastructure, human dependency or external OOF optimization. Original32 train pilot contexts checked for schema caps only; no claim that this replaces actual LLM outputs or their support-quality audit. Technical failure is retained, and other independent phases continue through the existing agent/supervisor. Resource serialization reuses unchanged wait_for_gpu, actual current IPIP50 worker identity including both generation and verifier. Do not initialize CUDA while predecessor worker is alive or another CUDA process exists. This is GPU resource waiting, not a dependence on predecessor scientific success. Training inventories precede optional test generation so all77nested comparison can begin sooner. All original scope/schema/prompts/caches/generation code unchanged.",
      "command": [
        "{python}",
        "-c",
        "import json,sys\nfrom pathlib import Path\nfrom experiments.research.jobs.rome_bfi2 import wait_for_gpu\nfrom experiments.research.inference.inventories import run\nfrom experiments.research.protocol import Budget\nout=Path(sys.argv[1]).resolve()\nwait_for_gpu(out,(1493757, ['9e024d10-4eb5-440f-9cf9-808e43f06ef1', '2803536']),Budget(out.parent,phase='P09'))\nproof=run(out,'rome-mbti60','train')\nprint(json.dumps({'complete':proof['complete'],'scope':'original_ROME_MBTI60_train_generation'}))\n",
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
