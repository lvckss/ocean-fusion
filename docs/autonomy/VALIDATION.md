# Validación del mecanismo — 9 de diciembre de 2026

**Resultado: completado.** Cinco fases consecutivas, seis intentos con sus seis
sesiones reales de `codex exec`, sin intervención humana durante la ejecución.
Solo se utilizaron datos sintéticos y CPU; no se inició investigación real,
extracción de embeddings ni entrenamiento costoso.

Ejecución final:
`experiments/results/autonomy/validation-20261209-final/`.
Prueba reproducible con un directorio nuevo:

```sh
.venv/bin/python -m experiments.autonomy.validate \
  --output experiments/results/autonomy/otra-validacion
```

## Evidencia observada

| Fase | Intentos | Resultado |
| --- | ---: | --- |
| Inventario | 1 | Cinco componentes existentes identificados por hash. |
| Protocolo | 1 | Tres pruebas existentes de leakage/checkpoints superadas. |
| Ridge anidado | 1 | Predicciones finitas 6 × 5; recuperación del supervisor sin repetir el trabajo. |
| MLP anidado | 2 | Fallo deliberado tras checkpoint, análisis del fallo, reanudación y predicciones finitas 6 × 5. |
| Informe | 1 | Métricas e informe sintéticos, sin selección por evaluación externa. |

El validador terminó forzosamente el primer supervisor con SIGKILL. Su trabajador
siguió vivo; un segundo supervisor recogió el mismo intento Ridge. Después el MLP
falló deliberadamente tras guardar el primer checkpoint y el segundo intento
utilizó la misma caché de entrenamiento. Ambos intentos conservan logs, recibos
y análisis de Codex. La prueba existente de restauración verifica además igualdad
exacta entre pesos reanudados y una ejecución limpia, incluidos RNG y optimizador.

Se revisaron los seis logs de Codex: cada uno contiene un `turn.completed`; los
únicos items fueron respuestas del agente, sin llamadas a herramientas. Se
comprobó que los 24 archivos del contrato conservaban sus hashes. Repetir `run`+sobre la ejecución completada no cambió el historial ni gastó llamadas nuevas.

Artefactos principales, relativos a la raíz del proyecto:

- [Prueba automática](../../experiments/results/autonomy/validation-20261209-final/validation.json).
- [Estado final](../../experiments/results/autonomy/validation-20261209-final/state.json).
- [Contrato y hashes](../../experiments/results/autonomy/validation-20261209-final/manifest.json).
- [Progreso Markdown](../../experiments/results/autonomy/validation-20261209-final/PROGRESS.md).
- [Historial](../../experiments/results/autonomy/validation-20261209-final/events.jsonl).
- [Prueba de supervivencia](../../experiments/results/autonomy/validation-20261209-final/crash-proof.json).
- [Análisis del intento fallido](../../experiments/results/autonomy/validation-20261209-final/attempts/mlp-01/analysis.json).
- [Informe sintético](../../experiments/results/autonomy/validation-20261209-final/REPORT.md).

SHA-256 del estado final registrado por el validador:
`97c03d6284799f5eb3c202c036e21f1396caff0536d2e4480d4b0572c6a612a8`.
Los artefactos completos son locales y están excluidos de Git por la regla
preexistente de `experiments/results/`.

## Pruebas del supervisor

Comando: `.venv/bin/python -m unittest discover -s tests -p test_autonomy.py -v`.
Resultado: **8 pruebas superadas**.

- Rechazo de evidencia alterada incluso después de completar la ejecución.
- Registro y análisis de todos los intentos fallidos y parada al agotar reintentos.
- Espera de un entrenador huérfano antes de reintentar, sin entrenamiento concurrente.
- Respuesta Codex ausente: nunca se acepta como éxito; revisiones acotadas.
- Cambio de protocolo: reanudación rechazada e historial conservado.
- SIGKILL del supervisor y exclusión mutua entre supervisores.
- STOP voluntario y recogida del mismo recibo al reanudar.
- Timeout y limpieza del proceso hijo y sus descendientes del mismo grupo.

También se comprobaron compilación de los módulos, `git diff --check` y rechazo
del plan de investigación deshabilitado.

## Incidencias conservadas y límites

El primer ensayo real, en `validation-20261209/`, se detuvo porque el resumen
de evidencia no incluía la forma de la matriz de predicciones. Se añadió el campo
explícito, sin relajar el criterio ni modificar el evaluador. Ese ensayo quedó
conservado. La ejecución `validation-20261209-v2/` pasó y la ejecución final volvió
a pasar después de añadir la recuperación del entrenador huérfano.

Esta prueba valida el mecanismo y la recuperación mediante trabajos pequeños;
no mide estabilidad térmica, rendimiento ni consumo durante días. Los procesos
externos permiten esperar entrenamientos largos sin una sesión Codex abierta.
La duración real y la recuperación numérica de cada futuro entrenamiento dependen
de sus checkpoints nativos. No se validó systemd en este entorno, que no ofrecía
bus de usuario; la guía proporciona su comando para el equipo del usuario.

El siguiente paso del estudio real sigue pendiente de autorización y de concretar
su contrato con el inventario real; [RESEARCH_PLAN.md](RESEARCH_PLAN.md) permanece
deshabilitado. No hay ningún proceso de investigación dejado en marcha.
