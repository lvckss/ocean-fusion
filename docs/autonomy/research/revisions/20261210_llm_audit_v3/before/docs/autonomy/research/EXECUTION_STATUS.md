# Estado de ejecución autorizado — 10 de diciembre de 2026

**Estudio incompleto y detenido antes de entrenamientos predictivos nuevos.**
La autorización de implementar y ejecutar ya está recibida; no se necesita volver
a solicitarla para el alcance aprobado. Las condiciones de parada siguen vigentes.

## Lo ejecutado con el supervisor existente

No se ha modificado `experiments/autonomy/run.py` ni creado otro supervisor.
Se ejecutaron cinco contratos técnicos finitos, con ocho revisiones reales de Codex:

| Contrato local | Resultado | Alcance |
| --- | --- | --- |
| `preparation/` | complete, 3 tareas aceptadas | Integridad real de cuatro memmaps completos, autores/folds/máscaras y calibraciones; pruebas sintéticas; lote ciego del corpus. Completar preparación no completa P00/P01 ni el contrato A. |
| `assets/` | blocked, descarga aceptada | Generador local fijado descargado y firmado. Primer smoke inválido: el adaptador había omitido el ejemplo JSON del prompt preregistrado. Fuentes e intentos conservados. |
| `assets_corrected/` | blocked | Adaptador corregido para cargar literalmente PROMPTS.md, sin cambiarlo ni variar modelo/límites. Ambos intentos producen listas incompatibles con el esquema; se respeta la parada. |
| `structured/` | blocked | Nueva versión de decodificación declarada antes de generar: gramática de tokens con los mismos prompts, modelo y límites. JSON válido en sintético; Codex veta la aceptación por evidencia insuficiente. Se conserva ese veto. |
| `structured_proof/` | complete, 1 tarea aceptada | Nueva prueba sintética con 542 callbacks reales de la gramática, 60 ítems y controles negativos del parser. Revisión exacta del modelo, hashes de prompts/código y presupuesto acumulado verificados. No completa una fase científica. |

Salidas bajo `experiments/results/research_bigfive_v1/`. Los contratos fallidos
conservan manifests, estados, recibos, respuestas y snapshots de sus fuentes.
Cambios posteriores de implementación requieren otro contrato firmado; no se
edita el estado de los anteriores ni se reinician sus presupuestos.

## Métodos implementados y comprobados en sintético

En `experiments/research/`:

- Etiquetas limitadas al fit, máscaras originales, firma de cachés y presupuesto
  acumulado. Selección de modelos/tabular dentro de CV interna y evaluación
  externa sellada. Transformaciones, kernels/RBF y priors con datos del train.
- Fusión con cross-fitting del procedimiento completo para comparar inclusión
  y modalidades de peso; sin optimizar sobre OOF externo.
- MBTI propio auditado como variante propia, no reproducción de los módulos
  ausentes de Alejandro; autodescripciones sin ejecutar scripts externos.
- Constructor C1 con gate humano, auxiliar MBTI local al fit, TF-IDF por contexto,
  momentos LUAR, selectores de posts y adaptadores a los entrenadores existentes.
- Inventarios oficiales materializados, reverse scoring, abstenciones y máscaras;
  las 77 configuraciones previstas de Ridge/CatBoost y controles con LUAR.
- Generación local sin argumentos de etiquetas y validación estricta de evidencias,
  citas, IDs y listas; verificación de correspondencia con los prompts firmados.
- Decodificación estructurada nativa para cuestionarios, con abstención y soporte
  limitado a IDs del contexto. Los resultados libres fallidos no se reparan ni
  reutilizan como salidas válidas. Esta versión cambia la implementación de la
  generación y queda registrada en [DECODING.md](DECODING.md).

**32 pruebas sintéticas nuevas pasan.** También pasaron las suites existentes de
semántica, fusión y supervisor dentro del contrato de preparación. Estos tests
no sustituyen las revisiones psicológicas ni demuestran que la integración de
todas las fases ya esté lista para ejecutar.

## Bloqueos actuales

1. **P01: dos revisiones humanas pendientes.** Se prepararon 376 muestras de
   train, tomando todos los casos cuando un estrato tenía menos de 100.
   Completar `preparation/corpus_review/annotations.csv` con dos identificadores
   humanos distintos, las decisiones `supported`/`explicit_bigfive` y notas.
   Las instrucciones están en `preparation/corpus_review/REVIEW_INSTRUCTIONS.md`.
   El gate rechaza anotaciones incompletas, desacuerdos y sustitución por modelos.
2. **Calidad del generador sobre corpus todavía sin evaluar.** La nueva versión
   estructurada supera únicamente la prueba técnica sintética. No demuestra el
   apoyo textual ni la atribución psicológica, las tasas de cobertura o la calidad
   exigida en P08/P09a. Esas auditorías humanas dobles siguen siendo obligatorias.
3. **Integración científica pendiente.** Falta materializar y verificar el grafo
   completo de tareas y sus bindings de fase: barridos por corpus, integración
   conjunta del híbrido, inferencia/calidad sobre autores, informes y export final.
   No existe todavía `ENABLED_PLAN_A.md` ni se declara listo el contrato A.

La arquitectura ROME Q2/Q3 sigue sin implementarse, conforme a la dependencia de
completar primero la comparación real Q1 Ridge/CatBoost. No hay un supervisor
entrenando en segundo plano a la espera de que los gates se resuelvan.

## Protección de datos y coste

Cero regresores nuevos entrenados con etiquetas reales, cero RMSE/OOF nuevos,
cero inferencias de encoders sobre posts y ninguna etiqueta test utilizada.
Los seis intentos de generación fueron exclusivamente sintéticos. Los fallos
no se presentan como comparaciones psicológicas ni como resultados de regresión.

En el punto de este registro: ocho llamadas Codex; aproximadamente 0,088 CPU h y
0,060 GPU h contabilizadas, 7.763 tokens de entrada y 4.009 de salida; unos 4,1 GB
nuevos, incluidos los pesos. No se usó una API pagada. Las cotas originales siguen
vigentes y el plazo de 28 días cuenta desde el primer contrato de preparación.

[Auditoría de ejecución](../../audits/research_execution_20261210.json) y
`experiments/results/research_bigfive_v1/execution_status.json` recogen hashes,
recibos, límites y pendientes. El estado dinámico de cada contrato está en su
`state.json`; repetir un run terminal no es una vía para ignorar sus bloqueos.

Para comprobar el saldo, sin entrenar:

```sh
.venv/bin/python -m experiments.research.verify remaining \
  --study experiments/results/research_bigfive_v1
```
