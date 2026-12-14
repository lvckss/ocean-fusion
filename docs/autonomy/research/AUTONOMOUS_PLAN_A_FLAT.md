# Investigación exploratoria autónoma v3.1 — contrato A plano

Corrección técnica anterior a métricas externas. Mantiene pool de componentes plano,
contrastes marginales y ablaciones, sin acumular selectores recursivos entre fases.
Los presupuestos son acumulados desde el primer contrato; no se reescriben estados.
El contrato anterior queda detenido con su recibo de interrupción y fuentes preservadas.
No se requiere intervención humana. Q2/Q3 solo después de Q1 válido aceptado.

```autonomy
{
  "enabled": true,
  "max_seconds": 2411200,
  "max_codex_calls": 40,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/*.py",
    "experiments/semantic_mil/*.py",
    "experiments/semantic_mil/protocol.json",
    "experiments/joint_fusion/*.py",
    "bigfive/*.py",
    "tests/*.py",
    "docs/autonomy/RESEARCH_PLAN.md",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "docs/autonomy/research/AUDIT_POLICY.md",
    "docs/autonomy/research/DECODING.md",
    "docs/autonomy/research/EXECUTION.md",
    "docs/autonomy/research/revisions/20261210_llm_audit_v3/change.json",
    "docs/audits/rome_20261209.json",
    "data/authors_train.csv",
    "data/authors_test.csv",
    "data/features_v3/tfidf_full/folds.csv",
    "data/features_v3/tfidf_full/target_mask_train.npy",
    "data/processed_v3/manifest.json",
    "data/features_v3/estilo/manifest.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/*/manifest.json",
    "data/models/research/*/source.json",
    "experiments/results/research_bigfive_v1/inputs/*-60.json",
    "experiments/results/research_bigfive_v1/inputs/ipip50.json",
    "experiments/results/research_bigfive_v1/corpus_audit_v3/audit.json",
    "experiments/results/research_bigfive_v1/corpus_audit_v3/annotations.csv",
    "experiments/results/research_bigfive_v1/corpus_audit_certificate_v3/audit_certificate.json",
    "pyproject.toml",
    "uv.lock",
    "docs/audits/alejandro_20261209.json",
    "experiments/results/research_bigfive_v1/inputs/alejandro_autodesc_source.py",
    "docs/autonomy/research/revisions/20261210_llm_audit_v3/flat_composition_correction.json"
  ],
  "tasks": [
    {
      "id": "p00",
      "criterion": "Fuentes y bindings reales cerrados; Protocolo y referencia reproducidos; Recursos y presupuesto viables; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P00",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P00",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P00/receipt.json",
      "timeout": 9720,
      "attempts": 1
    },
    {
      "id": "p01",
      "criterion": "IDs/autores/folds/máscaras intactos; Cero resultados confirmados restaurados; Precisión de restauración >= 0.95; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P01",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P01",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P01/receipt.json",
      "timeout": 38880,
      "attempts": 1
    },
    {
      "id": "p02",
      "criterion": "Precisión autodeclarada >= 0.90; Observación no inferida por valor cero; Corpus por representación contrastados internamente; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P02",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P02",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P02/receipt.json",
      "timeout": 38880,
      "attempts": 1
    },
    {
      "id": "p03",
      "criterion": "Equivalencia kernel lineal/concatenación <= 1e-8; Transformaciones y centrado exclusivamente train; Mismos bloques y datos por familia; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P03",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P03",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P03/receipt.json",
      "timeout": 38880,
      "attempts": 1
    },
    {
      "id": "p04",
      "criterion": "Tasas con denominador seguro; Crossfit auxiliar subordinado a cada fit; Controles de volumen/terceros/negación; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P04",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P04",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P04/receipt.json",
      "timeout": 58320,
      "attempts": 1
    },
    {
      "id": "p05",
      "criterion": "16 ramas consideradas sin filtro por RMSE aislado; Calibración válida por contexto de exclusión; Pesos efectivos sin doble conteo; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P05",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P05",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P05/receipt.json",
      "timeout": 38880,
      "attempts": 1
    },
    {
      "id": "p06",
      "criterion": "Sigma directa coincide <= 1e-6; Cero inferencias de encoder; Controles de media y capacidad MLP; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P06",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P06",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P06/receipt.json",
      "timeout": 25920,
      "attempts": 1
    },
    {
      "id": "p07",
      "criterion": "Mismos presupuestos de posts/tokens; IDs y cuerpos trazables; Ningún ranking entrenado con autor heldout; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P07",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P07",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P07/receipt.json",
      "timeout": 38880,
      "attempts": 1
    },
    {
      "id": "p08",
      "criterion": "Esquema e IDs/citas válidos en 100% de aceptados; JSON >= 0.99 tras un reintento; Apoyo textual/atribución >= 0.90 en auditoría doble; todos los gates científicos comunes. Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P08",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P08",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P08/receipt.json",
      "timeout": 77760,
      "attempts": 1
    },
    {
      "id": "p09a",
      "criterion": "Direct responses as features; nested Ridge/CatBoost; labels absent in generation; Q1 sealed before MoE implementation Explicitly automated exploratory audit, no human dependency. Fail closed on technical violations and exhausted cumulative or phase budgets. Quality branch failures use only registered fallbacks. No external-score release.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "run",
        "--phase",
        "P09a",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.pipeline",
        "verify",
        "--phase",
        "P09a",
        "--output",
        "{run}"
      ],
      "evidence": "phases/P09a/receipt.json",
      "timeout": 77760,
      "attempts": 1
    }
  ]
}
```
