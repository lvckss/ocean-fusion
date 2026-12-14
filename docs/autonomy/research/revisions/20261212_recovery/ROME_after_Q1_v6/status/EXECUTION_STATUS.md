# Ejecución científica vigente

Actualizado el12/12/2026. El objetivo completo sigue activo, sin dependencia humana.

- Q1 BFI-2 Ridge/CatBoost ya ejecuta44 configuraciones y19 procedimientos con nested CV5×3 en `q1_bfi2_first_v10`. Los1288 archivos de respuestas train están aceptados y fueron cargados/verificados realmente. La comparación aún no termina; ROME todavía no se implementa.
- `teacher_bfi2_v5_chunk09_test_remainder` genera los323 autores de test sin etiquetas, como único trabajo GPU. Sus features no intervienen en el ajuste CV de Q1.
- `autonomous_core_v6` continúa P00/P01/P02/P03 con el supervisor existente. P00 aceptado. La auditoría P02 conserva400 votos originales comprobados; falló.9 y se mantiene el fallbackM4 cero.
- El contrato C0 anterior terminó P00/P01. Los siete procedimientos de texto autodescriptivo terminaron y están aceptados; ninguno mejora al base. Se conservan todos los negativos y contrastes, en [su informe](results/AUTODESCRIPTIVE_TEXT_V5.md).
- Los retardos nativos mostraron el error real «Selected model is at capacity». El certificado BFI-2 se aceptó en el siguiente intento, sin generar de nuevo. La revisión de asignación de recursos registra62 llamadas ya consumidas y35 unidades pendientes con dos revisiones cada una:132 total,600s por revisión. Fuentes previas, consumo y fecha original conservados; CPU/GPU/RAM/disco/tiempo/presupuesto económico y todas las garantías científicas intactos.
- Otros inventarios: generador por batches implementado y cuatro pruebas superadas;64 casos técnicos reales sobre32 contextos train,4038 tokens de prompt y962 de gramática como máximos. No son respuestas inferidas ni validación psicológica. Cuatro planes preparados, aún sin lanzar.

Los358 registros descriptivos contienen controles y versiones repetidos; no son358 experimentos independientes. El mínimo observado28,3153 incluye MBTI cuyo auditado de fuente falló: no promueve por sí solo un modelo final. Se mantienen los folds, máscaras, cross-fitting completo, selección exclusivamente interna y protección de etiquetas de test. Las decisiones tras scores externos son exploratorias.

Siguen pendientes la integración P04–P10, arquitecturas semánticas restantes, híbrido, evidencias LLM, generación/comparación de todos los inventarios, ROME y consolidación final. Un contrato finito completo no equivale al estudio terminado.

Estado operativo verificable y próximos pasos: `experiments/results/research_bigfive_v1/agent_continuation.json`.

## Avance posterior: P02, RBF y preparación de P04

P02 está aceptado en el núcleo; conserva el resultado negativo de calidad y P03 ejecutaM4 cero. Q1 completó sus cuatro familias individuales y11/19 informes en la última comprobación; faltan las fusiones restantes y aceptación. No hay código ROME todavía.

El contraste independiente de estilo RBF ya terminó y está aceptado: base+RBF global28,96864 frente a28,97575, diferencia−0,00711 con ICcondicional[−0,05667;0,04655]. Se conservan los negativos. [Informe](results/STYLE_RBF_V6.md). Los362 registros globales incluyen versiones/controles repetidos.

La integración exacta de conteos P04 pasa cinco pruebas y reproduce las dos identidades originales sobre1611autores, también al reconstruir desde P05. El planAUTONOMOUS_P04_CACHED_V6.md está preparado; necesita P03aceptado y su auditoría real150muestras/300votos. Las150muestras están listas, los votos aún no se generaron. P04 no está ejecutado ni aceptado. El único trabajo GPU continúa siendo BFI2test.

## Controles MLP originales en CPU

Se añadieron dos trabajos con el supervisor existente: `semantic_mean_mlp_cpu_v6` y `pooling_mean_mlp_cpu_v6`,13procedimientos cada uno. Usan exactamente el modelo/entrenador original,hidden16,dosAdamW,parada y selección internas. CPUFP32 es una variante explícita de ejecución; no se reutilizan numéricamente checkpointsCUDABF16. Datos, folds, máscaras y embeddings existentes conservados. No se implementó ROME.

Tres pruebas reales de integración superadas, incluida reproducción exacta entre procesos con distintos defaults de threads y rechazo de máscara de checkpoint alterada. El verificador nuevo ya comprobó86contextos reales y1204modelos CPU, sin entrenar ni inferir. Son comprobaciones parciales, no aceptación de fases. Los ocho modelos individuales ya terminaron; las fusiones restantes continúan. Se mantienen negativos y todas las opciones.

## Finalización de los controles MLP y respuestas BFI-2

Ambos trabajos MLP en CPU están completos y aceptados:26informes nuevos,80contextos/1120checkpoints auditados por familia. S3individual29,52187; adición global al base28,90046, diferencia−0,07529 e ICcondicional[−0,13256;−0,01964]. No es confirmación independiente tras selección adaptativa. [Pooling](results/POOLING_MLP_CPU_V6.md) y [medias semánticas](results/SEMANTIC_MLP_CPU_V6.md). Los388 registros incluyen controles/versiones repetidos.

Las respuestas BFI-2 ya cubren1611autores con aceptación nativa y verificación real; las1288filas de entrenamiento permanecen idénticas tras generar test. No se leyeron etiquetas test. La GPU ahora ejecuta la auditoría P04 original150muestras/300votos. Q1 y P03 continúan; ROME todavía no se implementa.

Se verificó compatibilidad real de1008checkpoints históricos CUDA de12familias para reutilización futura con firmas exactamente coincidentes. No se mezclan con CPUFP32 ni se da por completada la integración híbrida.
