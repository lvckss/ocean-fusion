# Certificación tras reparar la colisión real del run04

Se inicia solo después de aceptar la generación05. Se conservan el veto04
y los archivos ambiguos originales. Se sustituyen únicamente502/503 por
sus salidas nuevas reales con claves propias, iguales en valores null; las
otras126 respuestas se reutilizan sin cambio. No se repite inferencia aquí.

```autonomy
{
  "enabled": true,
  "max_seconds": 1800,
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
    "experiments/research/inference/teacher_certificate.py",
    "experiments/research/jobs/q1_bfi2.py",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk04/teacher_chunk.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk04/state.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk05/teacher_chunk.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk05/state.json"
  ],
  "tasks": [
    {
      "id": "teacher-bfi2-chunk",
      "criterion": "Certify all128 existing source04 authors after the REAL empty-author cache collision is repaired, never bypass it. Source04 generation/verifier returned0 but its scientific reviewer correctly rejected502/503 sharing one file. Preserve that veto. Require supervisor-accepted repair producer05, real newly generated per-author empty keys, exact original prompts/model/batch signatures, source bodies/offsets/author ownership, per-output SHA and positive grammar callbacks. Only the demonstrated empty-context collision may replace an original source call, and only with a real accepted replacement containing the identical60 null values/support lists; never change nonempty answers or fabricate responses. The original source hashes and both old/new repaired hashes remain explicit. All other compatible source04 responses are reused unchanged, with zero new inference in this certificate. Original parser requires60 schema positions and permits0..60 FINITE answers, including valid all-null abstentions with empty supports. No finite-count minimum or author dropping. Original reviewer result/log/analysis files are verified and preserved; prior_reviews of a new controller may be empty. No Q1/psychological-validation claim. Test labels absent, no supervised fitting, existing supervisor, no economic spending.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.inference.teacher_certificate",
        "run",
        "--output",
        "{run}",
        "--source",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk04",
        "--offset",
        "0",
        "--size",
        "128",
        "--repair-run",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk05"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.inference.teacher_certificate",
        "verify",
        "--output",
        "{run}",
        "--source",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk04",
        "--offset",
        "0",
        "--size",
        "128",
        "--repair-run",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk05"
      ],
      "evidence": "teacher_chunk.json",
      "timeout": 900,
      "attempts": 1
    }
  ]
}
```
