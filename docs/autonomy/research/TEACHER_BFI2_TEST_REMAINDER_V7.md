# BFI2: completar features de test, sin etiquetas

Se mantiene el teacher y los lotes fijos originales. Solo cambia el punto
de control: un tramo hasta completar los323 autores de test. La procedencia
completa se guarda en un sidecar firmado y cada respuesta se verifica
contra su autor, texto, modelo y prompt reales. La evidencia compacta evita
el límite de entrada observado sin suprimir ninguna muestra o garantía.
Se inicia tras finalizar el proceso GPU anterior. Los planes128-autores
anteriores siguen conservados como alternativa, todavía no iniciados.


Revisión operativa:600s para la revisión nativa tras dos timeouts reales de180s.
Configuraciones, datos y validación científica intactos.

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
    "docs/autonomy/research/revisions/20261212_recovery/native_review_allocation_v6/PHASES.json"
  ],
  "tasks": [
    {
      "id": "teacher-bfi2-chunk",
      "criterion": "Complete the original 323 test-author feature BFI2 response roster using the unchanged original frozen teacher/model, prompts, SDPA batch4 fixed author groups, dtype and response signatures. Only execution checkpoint/evidence serialization changes: full generation provenance remains in a hashed sidecar, while nativeJSON keeps every certified file/callback/context/prompt signature and actual verification summary below the observed1MiB toolinput limit. Reuse all compatible existing responses, contexts and embeddings; never alias legacy eager/fullmetadata outputs or ambiguous empty keys, never fabricate missing authors. Run only after prior GPUjob actual terminal, maxoneGPU. For train, stop generation exactly at original1288train boundary; do not wait for323test feature rows before allowing later independent Q1 CV. Test feature generation receives no target labels and begins after full train receipt accepted. Actual verifier must recheck each certified rawresponse file SHA, author-bound filename/header/model/prompt/inventory/batch/decoder signature, nullable60-entry parser/mask, positive actual grammar callbacks, original sourcebodySHA/offset/owner and complete requested roster plus prior actual nativeaccepted coverage. Keep the full sidecar unchanged and verify its SHA. Report new actual generation calls separately from already cached files reverified; no fake new-call or psychological-validity claims. Strictly retain every original author and valid null abstention, original method and modelrevision; full1611responses/allthreeinventories/Q1 comparison and laterROME remain required. No supervised fitting, BigFive labels, test labels, economic spending, new supervisor or human dependency. Same cumulative real resource ledger and existing local resource technicalstops; no budget reset or source-contract modification. This job is not acceptance of Ridge/CatBoost, ROME, psychometric validity or fullP09.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.inference.teacher_roster",
        "run",
        "--output",
        "{run}",
        "--scope",
        "test"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.inference.teacher_roster",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "teacher_chunk.json",
      "timeout": 10800,
      "attempts": 1
    }
  ]
}
```
