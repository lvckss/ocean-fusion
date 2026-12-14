# ROME BFI-2: comparación completa de arquitecturas

12/12/2026. Diecinueve procedimientos completos y aceptados por el supervisor existente, después de la comparación Q1 Ridge/CatBoost BFI-2 aceptada. Son resultados de regresión Big Five en nuestro corpus; no una reproducción de PANDORA ni una validación psicológica de las respuestas inferidas.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional |
| --- | ---: | ---: | --- |
| Base | 28.97575 | — | — |
| Q0 | 29.48396 | +0.50821 | [+0.30760; +0.71917] |
| Q2 | 29.47943 | +0.50368 | [+0.30010; +0.71072] |
| Q3 | 29.52774 | +0.55199 | [+0.35610; +0.75442] |
| Q3-P | 29.58270 | +0.60695 | [+0.41961; +0.80044] |
| Q3-noaux | 29.77622 | +0.80047 | [+0.59184; +1.01552] |
| ROME-all26-selector | 29.52307 | +0.54732 | [+0.35844; +0.74092] |
| base+Q0-global | 28.89673 | -0.07901 | [-0.13999; -0.01390] |
| base+Q0-trait | 28.90752 | -0.06823 | [-0.13201; -0.00160] |
| base+Q2-global | 28.90077 | -0.07498 | [-0.14261; -0.00768] |
| base+Q2-trait | 28.90918 | -0.06657 | [-0.13692; +0.00525] |
| base+Q3-global | 28.95952 | -0.01622 | [-0.08522; +0.05457] |
| base+Q3-trait | 28.96650 | -0.00924 | [-0.07961; +0.06203] |
| base+Q3-P-global | 28.96037 | -0.01538 | [-0.07387; +0.04278] |
| base+Q3-P-trait | 28.97762 | +0.00187 | [-0.05750; +0.06062] |
| base+Q3-noaux-global | 28.97975 | +0.00401 | [-0.05481; +0.06622] |
| base+Q3-noaux-trait | 29.00075 | +0.02500 | [-0.03545; +0.08939] |
| base+ROME-all26-selector-global | 28.93705 | -0.03870 | [-0.10158; +0.02535] |
| base+ROME-all26-selector-trait | 28.94521 | -0.03054 | [-0.09775; +0.03546] |

El menor RMSE descriptivo del bloque es 28,89673, al añadir Q0 global al ensemble. Q0 es el control neuronal sin cuestionario: el resultado no se puede atribuir a ROME ni a supervisión LLM. Frente al base, la diferencia es −0,07901 y el intervalo condicional [−0,13999; −0,01390]. Los pesos se aprendieron exclusivamente en el entrenamiento de cada fold externo; este mínimo entre experimentos no es un ganador confirmado independientemente.

La variante con supervisión intermedia de un solo experto Q2 global obtiene 28,90077. Su diferencia respecto al control Q0 global es +0,00403, IC condicional [−0,04723; +0,05734]. No demuestra mejora respecto al control. Las arquitecturas, capacidad y selección difieren: no se identifica un efecto causal de las respuestas. La mezcla de expertos Q3 global obtiene 28,95952; los priors Q3-P global, 28,96037. La selección interna entre las 26 configuraciones obtiene 29,52307 individual y 28,93705 como adición global. Se conservan todos los resultados, sin seleccionar familias mediante OOF externas.

El contraste individual Q3 frente a Q3-noaux tiene diferencia −0,24848, IC condicional [−0,41707; −0,09285]. Como adición global la diferencia es −0,02023, IC [−0,07488; +0,03010]. Es una señal descriptiva de la ablación en este diseño; no una mejora confirmatoria del ensemble ni del método publicado. Q3-P global frente a Q3 global cambia +0,00084, IC [−0,04464; +0,04789]. Se exportan los 21 contrastes de controles completos, no solo estos ejemplos.

El protocolo conserva cinco folds externos originales, tres internos, 1288 autores, 6404 etiquetas observadas y 36 ausentes; ceros válidos. La selección de configuraciones, épocas, normalizadores, priors y pesos se limita al entrenamiento correspondiente. La fusión usa cross-fitting completo de las ramas afinadas. Las 26 configuraciones y reglas de parada permanecieron intactas durante el experimento. La segunda semilla conserva configuración y épocas, sin reselección.

Se verificaron los 19 procedimientos, 120 contextos anidados, 6480 referencias de checkpoints, 60 fusiones y 360 crossfits completos de ramas. Las referencias de checkpoints incluyen reutilización, no equivalen a 6480 entrenamientos nuevos independientes. El verificador comprobó máscaras, normalizadores, priors, épocas y réplica sin nuevos ajustes. Las cinco pruebas sintéticas previas están vinculadas por su log y no se presentan como evidencia predictiva del corpus.

Las respuestas BFI-2 fueron generadas por autor sin etiquetas Big Five, tipos verdaderos, ejemplos etiquetados o información de otros autores. El entrenamiento Answer utiliza únicamente respuestas auxiliares del entrenamiento correspondiente. Ningún modelo recibe respuestas LLM ni máscaras individuales del autor predicho durante inferencia. Q0 y Q3-noaux no usan respuestas docentes. Se reutilizan LUAR y los embeddings existentes; solo se codificaron las 60 preguntas nuevas.

La incertidumbre usa 2000 remuestreos pareados por autor, semilla 20261125 y máscaras originales. Los 18 contrastes frente al base y los 21 controles están condicionados en OOF fijas; no repiten todo el entrenamiento ni corrigen multiplicidad o selección adaptativa. Los contrastes no cambian pesos, hiperparámetros, arquitectura o familia del modelo final.

La comparación de tres inventarios, su auditoría semántica equilibrada de 200 pares, la consolidación P09 completa y el híbrido final siguen pendientes. Q1 BFI-2 ya se completó antes de implementar ROME. El resultado actual no permite trasladar las mejoras de clasificación publicadas a regresión continua.

Artefactos: `rome_bfi2_v6/rome_bfi2.json`, sus 19 informes/predicciones, `ROME_BFI2_paired_uncertainty_v6.json`, `ROME_BFI2_controls_uncertainty_v6.json` y `rome_completed_v6/export_rome.py`. El agregado tiene 443 filas, con versiones y controles repetidos; no 443 estudios independientes. Los presupuestos de los recibos son compartidos y acumulados; no se atribuye el gasto global a este experimento.
