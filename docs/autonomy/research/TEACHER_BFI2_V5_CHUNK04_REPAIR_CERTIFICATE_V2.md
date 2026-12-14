# Certificación de reparación con aceptación del productor explícita

La primera certificación quedó vetada por no incluir en el JSON la
aceptación nativa del productor y sus llamadas reales, aunque el código
las comprobaba. Se conserva ese veto y se exponen ahora esos mismos
recibos verificados. No se repite inferencia ni se cambia la reparación.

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
      "criterion": "Certify all128 existing source04 authors after the REAL empty-author cache collision is repaired, never bypass it. Source04 generation/verifier returned0 but its scientific reviewer correctly rejected502/503 sharing one file. Preserve that veto. Require supervisor-accepted repair producer05, real newly generated per-author empty keys, exact original prompts/model/batch signatures, source bodies/offsets/author ownership, per-output SHA and positive grammar callbacks. Only the demonstrated empty-context collision may replace an original source call, and only with a real accepted replacement containing the identical60 null values/support lists; never change nonempty answers or fabricate responses. The original source hashes and both old/new repaired hashes remain explicit. All other compatible source04 responses are reused unchanged, with zero new inference in this certificate. Original parser requires60 schema positions and permits0..60 FINITE answers, including valid all-null abstentions with empty supports. No finite-count minimum or author dropping. Original reviewer result/log/analysis files are verified and preserved; prior_reviews of a new controller may be empty. No Q1/psychological-validation claim. Test labels absent, no supervised fitting, existing supervisor, no economic spending. Inline evidence must explicitly include supervisor_native_accepted, the exact producer native acceptance decision/analysis/evidence hash, generation+verification returncode0, actual replacement generation-call records with positive callbacks and own author indices, and verified new author-bound filenames. A path/hash alone is insufficient for the JSON-only reviewer; the verifier already checks all these actual files. This adds explicit evidence only, not a new inference, altered questionnaire value or relaxed condition.",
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
