# Estado científico actual — investigación autónoma Big Five

La investigación continúa. **Menor RMSE medio observado: 28,316021**, ensemble original + Kernel Fusion lineal F1 con pesos globales. La base obtiene 28,975749. Es un contraste descriptivo de un procedimiento anidado, no una estimación independiente de seleccionar un ganador entre sucesivos experimentos. Ninguna etiqueta de test se ha utilizado.

El supervisor existente `experiments.autonomy.run` está intacto. Los contratos completos de kernels (16 procedimientos), MBTI (19), autodescripciones/estilo (19), pooling fijo (9), pooling adaptativo independiente (9) y tres vistas R3 están aceptados. Son bloques independientes; no acreditan todavía los P02–P07 completos ni la consolidación híbrida final.

El controlador v4 se detuvo mediante su STOP nativo para preparar una corrección numérica. Su worker P01 sigue entrenando bajo las fuentes originales; no se ha matado ese proceso. El mezclador actual rechaza más de8 ramas y el futuro pool plano supera ese número. El solver del mismo objetivo en `bigfive/_simplex_large.py` pasa3 tests y90 escenarios hasta100 ramas, pero todavía no está conectado. Se integrará con contrato nuevo cuando el worker afectado termine, conservando el camino exacto para≤8 y sus cachés compatibles. No se recortarán ramas ni se modificarán fuentes congeladas durante el entrenamiento.

## Resultados aceptados

Los pesos de todas las adiciones fijas se aprenden mediante cross-fitting de las ramas completamente ajustadas dentro del entrenamiento. Cada modo es un procedimiento prefijado; no se elige con los scores externos. Menor RMSE es mejor.

| MBTI | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| M1 | 30,406515 | 28,975749 | 28,998735 |
| M2 | 29,523354 | 28,860711 | 28,874933 |
| M3 | 29,092837 | 28,626698 | 28,607507 |
| M4 | 29,050631 | 28,665125 | 28,652407 |
| M5 | 29,110576 | 28,683108 | 28,673279 |
| M6 | 29,036660 | 28,657762 | 28,642552 |

La precisión semántica de la extracción MBTI sigue bajo su auditoría separada. Una mejora predictiva no valida psicológicamente esas mediciones. M1 se conserva a pesar de su RMSE individual y del resultado negativo de su adición por rasgo.

| Kernel/Late, mismas palabras+caracteres+estilo+M4 | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| F1 | 28,351288 | 28,316021 | 28,321164 |
| F2 | 28,395953 | 28,353575 | 28,368800 |
| F1-F2-selector | 28,395953 | 28,353575 | 28,368800 |
| F0-global | 28,673285 | 28,658886 | 28,632944 |
| F0-trait | 28,689588 | 28,665677 | 28,644657 |

M4 y las familias F1/F2 estaban prefijados en el plan. El selector interno F1/F2 es un procedimiento distinto y no se cambia al observar que F1 obtuvo menor score externo.

| Autodescripciones/estilo | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| autodesc_counts | 30,300852 | 28,981717 | 29,000150 |
| autodesc_presence | 30,312524 | 28,978320 | 29,002247 |
| autodesc_rates | 30,397073 | 28,975749 | 28,998893 |
| volume | 30,420592 | 28,975749 | 28,993661 |
| style_hist | 29,887577 | 28,934669 | 28,950138 |
| style-rbf | 29,489915 | 28,968640 | 29,010380 |

Persisten los experimentos de auxiliares MBTI y de textos seleccionados/emparejados, además de la integración completa P04. No se descartan estos modelos por su rendimiento aislado.

| Pooling LUAR Ridge | Individual | +base global fijo | +base por rasgo fijo | +base adaptativo interno |
|---|---:|---:|---:|---:|
| S0 | 29,321682 | 28,948272 | 28,964236 | 28,976429 |
| S1 | 30,061030 | 28,991084 | 28,994153 | 28,975749 |
| S2 | 29,382480 | 28,978209 | 28,992329 | 28,992549 |
| S3 | 29,382942 | 28,978274 | 28,992461 | 28,992461 |

R3-32 individuales aceptados: LUAR29,274135; MPNet29,822076; TFIDF palabras+caracteres29,626655. Sus complementariedades y los demás métodos/k siguen pendientes. El control previo Ridge C0 palabras obtiene29,174336 y se distingue de un control palabras+caracteres.

## Incertidumbre e interpretación

Bootstrap pareado de autores,2000 réplicas y máscaras originales: para base+F1 global, ΔRMSE−0,659728 e intervalo95% condicional [−0,843375;−0,471759]. Para F1 menos F2, intervalo [−0,115099;0,020473], que incluye cero. Para estilo HistGB global frente a base, [−0,086703;0,002680], también incluye cero.

Estos intervalos están condicionados a las OOF guardadas: no incluyen refits completos, corrección por selección adaptativa ni ajuste por múltiples comparaciones. Se registran todos los contrastes; no sustentan una afirmación confirmatoria sobre el ganador observado. Informes completos: `scientific_results_v5.csv`, `kernel_paired_uncertainty_v5.json`, `mbti_paired_uncertainty_v5.json`, `autodesc_paired_uncertainty_v5.json` y `fixed_fusion_paired_uncertainty_v5.json`, bajo `experiments/results/research_bigfive_v1/`.

## Cuestionarios y ROME

BFI-2:416 autores certificados; chunk04 genera128 nuevos. El chunk03 produjo256 respuestas con éxito, pero ambas llamadas de revisión superaron el límite real de1.048.576 caracteres (entrada1.292.709). Las certificaciones03/04 aceptaron dos partes128+128 tras revalidar archivos, firmas, autores, cuerpos y offsets, sin regeneración. Se conservan el fallo original y los dos vetos intermedios que confundieron60 posiciones con60 valores finitos. El parser original siempre permite abstenciones null; no se cambió ninguna respuesta, máscara ni criterio de integridad.

El contrato preparado vigente es [Q1_BFI2_FIRST_V6.md](Q1_BFI2_FIRST_V6.md). La CV exige las respuestas certificadas de todos los1288 autores originales de entrenamiento. Los323 autores de test continúan generándose en paralelo y siguen requeridos para la predicción Q1 final y la finalización del estudio. No se fabrican ni omiten filas de entrenamiento. Esperar features de test para empezar una CV que no las usa era una dependencia innecesaria; se retiró explícitamente antes de observar scores Q1.

Se conservan44 configuraciones BFI-2 Ridge/CatBoost raw/aggregate, con/sin LUAR, sus seis familias/controles y doce complementariedades:19 procedimientos incluyendo base. Cuatro tests verifican las máscaras, las firmas, el rechazo de cobertura de entrenamiento parcial, la reutilización exacta y la igualdad bit a bit de CV con features de test ausentes o extremas. El contrato V5 nunca se inició y queda archivado como anterior.

ROME sigue sin implementarse: primero debe aceptarse la comparación predictiva real Ridge/CatBoost y sus complementariedades. Los inventarios ROME-MBTI60/IPIP50, los26 controles neuronales y la consolidación/evaluación final permanecen en el alcance. No se equiparan preparaciones o chunks con esos experimentos.

Las160 primeras respuestas tienen81 vectores diferentes entre159 autores con texto y sesgo hacia extremos; es un diagnóstico sin etiquetas, no validación psicológica. No se cambia el teacher por sus resultados externos.

## Protocolo, recursos y trazabilidad

Se mantienen cinco folds externos originales, tres internos,6404 etiquetas observadas y36 ausentes, incluyendo ceros válidos. Selección de características, hiperparámetros, arquitecturas, componentes y pesos exclusivamente interna. Cada transformación se ajusta solo en su entrenamiento. No se optimiza con OOF externas ni se accede a etiquetas de test. Las decisiones adaptativas se registran como exploratorias.

No hay dependencia humana ni gasto económico. La auditoría del corpus conserva376 muestras y752 votos LLM: acuerdo86,44%,51 discrepancias y217 casos dudosos; consenso de restauración53%<95%, por lo que continúa C0. No se presenta como validación humana; revisión humana posterior opcional.

Se reutilizan embeddings y momentos verificados. El batching SDPA4 redujo el tiempo observado del benchmark4,26x; el decoder incremental no mejoró y se conserva como negativo. Reutilización por claves exactas, namespaces privados de escritura y enlaces solo a archivos completos:3258 nuevos de bloques/Grams/fits hacia el core y3467 hacia el job de kernels, además de422 del pooling fijo. Nunca se comparten temporales ni se sobrescriben destinos.

El contador de ajustes y tokens locales es telemetría; no se aplica el límite arbitrario de25.000. El consumo real se conserva en `usage.json`, sin reiniciar fecha ni cuotas acumuladas. Las asignaciones locales se revisan autónomamente según mediciones sin cambiar el evaluador. Supervisor original intacto.

Fuentes y decisiones: `revisions/20261210_compute_budget_v4/`; política vigente: [SCIENTIFIC_AUTONOMY.md](SCIENTIFIC_AUTONOMY.md). Estado previo completo, conservado antes de consolidar este documento: [historial](revisions/20261210_compute_budget_v4/status_consolidation/EXECUTION_STATUS_before.md). Todos los contratos, vetos y snapshots anteriores se conservan.
