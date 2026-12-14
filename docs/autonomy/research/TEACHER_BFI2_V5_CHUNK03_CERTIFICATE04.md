# Certificación de respuestas existentes con máscara nullable explícita

Los vetos previos confundieron60 posiciones del cuestionario con60 valores
finitos y el campo prior_reviews del controlador nuevo con el historial
archivado. El parser original siempre permite abstenciones null; se verifican
las60 posiciones y se conserva todo autor. Los logs/resultados previos se
verifican por archivo y hash. No se repite inferencia ni se cambia ninguna
respuesta, máscara, modelo o protocolo.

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
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk03/teacher_chunk.json",
    "experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk03/state.json"
  ],
  "tasks": [
    {
      "id": "teacher-bfi2-chunk",
      "criterion": "Certify exactly128 already-generated BFI2 responses from the original256-author chunk, with no new inference or supervised fitting. Original generation and original verifier returned0; native reviews were rejected solely because1292709 input characters exceeded1048576. Preserve both failed reviews and all original evidence. Reverify every actual response SHA, exact model/inventory/prompt/backend/group/context signature, source-body SHA and byte-exact character offsets and author rows against label-free original PostCorpus. Include original per-output context/message/cache hashes and fragment records, synchronized generation timing and memory <=min10GiB/85%, strict60-item parsing and positive grammar callbacks. Original model/revision,4096 prompt/2048 body/1024 output caps unchanged; zero labels, zero new LLM calls, no Q1 or psychological-validity claim. This is posthoc evidence partitioning only, not a smaller author coverage target; all1611 remain required and both disjoint parts must be accepted. Existing supervisor only. IMPORTANT ORIGINAL NULLABLE SCHEMA: exactly60 item IDs,60 response entries and60 support lists are required; 0 through60 FINITE answers are valid. Null is a supported abstention in the frozen original parser, including all60 nulls with empty support. No finite-answer minimum, invented response, dropped author or relaxed mask is permitted. strict_parser_passed does NOT mean60 finite values. Verify explicit per-author array counts and abstention counts. Original review result/log files and hashes are preserved and reverified in original_failed_reviews_preserved_and_verified; prior_reviews of this new controller is correctly empty and is not their storage location. No scientific condition changed; clarify existing missingness semantics only.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.inference.teacher_certificate",
        "run",
        "--output",
        "{run}",
        "--source",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk03",
        "--offset",
        "128",
        "--size",
        "128"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.inference.teacher_certificate",
        "verify",
        "--output",
        "{run}",
        "--source",
        "/home/lvcks/Documents/CUARTO/TECLIN/P5/experiments/results/research_bigfive_v1/teacher_bfi2_v5_chunk03",
        "--offset",
        "128",
        "--size",
        "128"
      ],
      "evidence": "teacher_chunk.json",
      "timeout": 900,
      "attempts": 1
    }
  ]
}
```
