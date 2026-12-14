# Plan de validación autónoma (solo CPU y datos sintéticos)

Plan finito: cinco fases y seis intentos previstos, incluido un fallo deliberado.
No lee el corpus, no descarga modelos y no inicia la investigación Big Five.
Cada tarea ejecuta un comando, su verificador y una sesión nueva de `codex exec`.
El JSON de abajo es el contrato ejecutable; los checks efectivos se publican en
`PROGRESS.md` del directorio de resultados. La prueba puede detener el supervisor
durante la fase 3 y reanudar automáticamente el MISMO trabajo.

## Fase 1 — Inventario

- [ ] `inventory`: existen los cinco componentes reutilizables; hashes registrados;
  `inventory.json.complete == true`; no se accede a datos reales.

## Fase 2 — Protocolo

- [ ] `guards`: pasan tres pruebas existentes: normalización solo con train,
  restauración exacta de RNG/optimizador y mutación de etiquetas externas sin
  efecto en épocas, candidatos, predicciones ni fusión.

## Fase 3 — Entrenamiento de referencia

- [ ] `ridge`: `semantic_fold` Ridge, 18 autores fit, 6 de evaluación y 3 folds
  internos. Predicciones finitas 6 × 5 y sin solapamiento de autores. El proceso
  espera 8 s adicionales para probar la recuperación del supervisor.

## Fase 4 — Entrenamiento con recuperación

- [ ] `mlp`: `semantic_fold` MLP, una época, CPU. El primer intento falla justo
  después de guardar un checkpoint; el segundo reanuda. Se exigen checkpoint,
  marca del fallo y predicciones finitas 6 × 5. Codex analiza AMBOS intentos.

## Fase 5 — Informe y parada

- [ ] `report`: métricas con `bigfive.models.metrics`, informe Markdown, resultados
  solo sintéticos, ninguna selección por score externo; supervisor `complete`.

## Contrato ejecutable

Los comandos son listas argv fijas, sin shell y sin interpolación de texto de
Codex. Solo se expanden `{python}` y `{run}`. El límite de 900 s incluye las
interrupciones y no se reinicia al reanudar. Máximo 2 intentos de entrenamiento
MLP, 2 intentos de análisis por ejecución y 14 llamadas Codex en toda la prueba.

```autonomy
{
  "enabled": true,
  "max_seconds": 900,
  "max_codex_calls": 14,
  "codex_timeout": 90,
  "review_attempts": 2,
  "environment": {"CUDA_VISIBLE_DEVICES": ""},
  "protected": [
    "experiments/autonomy/*.py",
    "bigfive/*.py",
    "experiments/semantic_mil/*.py",
    "experiments/semantic_mil/protocol.json",
    "tests/test_semantic_mil.py",
    "pyproject.toml",
    "uv.lock"
  ],
  "tasks": [
    {
      "id": "inventory",
      "criterion": "Cinco componentes existentes identificados por hash; sin datos reales",
      "command": ["{python}", "-m", "experiments.autonomy.smoke", "inventory", "--output", "{run}"],
      "verify": ["{python}", "-m", "experiments.autonomy.smoke", "verify", "--name", "inventory", "--output", "{run}"],
      "evidence": "inventory.json", "timeout": 30, "attempts": 1
    },
    {
      "id": "guards",
      "criterion": "Tres pruebas existentes de leakage y checkpoint superadas",
      "command": ["{python}", "-m", "experiments.autonomy.smoke", "guards", "--output", "{run}"],
      "verify": ["{python}", "-m", "experiments.autonomy.smoke", "verify", "--name", "guards", "--output", "{run}"],
      "evidence": "guards.json", "timeout": 90, "attempts": 1
    },
    {
      "id": "ridge",
      "criterion": "Ridge anidado sintético terminado; 6x5 predicciones finitas; autores disjuntos",
      "command": ["{python}", "-m", "experiments.autonomy.smoke", "train", "--name", "mean_ridge", "--delay", "8", "--output", "{run}"],
      "verify": ["{python}", "-m", "experiments.autonomy.smoke", "verify", "--name", "mean_ridge", "--output", "{run}"],
      "evidence": "mean_ridge.json", "timeout": 60, "attempts": 1
    },
    {
      "id": "mlp",
      "criterion": "MLP anidado sintético terminado tras fallo deliberado y checkpoint; 6x5 finitas",
      "command": ["{python}", "-m", "experiments.autonomy.smoke", "train", "--name", "mean_mlp", "--fail-once", "--output", "{run}"],
      "verify": ["{python}", "-m", "experiments.autonomy.smoke", "verify", "--name", "mean_mlp", "--output", "{run}"],
      "evidence": "mean_mlp.json", "timeout": 60, "attempts": 2
    },
    {
      "id": "report",
      "criterion": "Informe sintético con métricas de ambos modelos y sin selección por OOF externo",
      "command": ["{python}", "-m", "experiments.autonomy.smoke", "report", "--output", "{run}"],
      "verify": ["{python}", "-m", "experiments.autonomy.smoke", "verify", "--name", "report", "--output", "{run}"],
      "evidence": "report.json", "timeout": 30, "attempts": 1
    }
  ]
}
```
