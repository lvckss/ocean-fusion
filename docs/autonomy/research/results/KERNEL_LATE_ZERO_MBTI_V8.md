# Kernel Fusion y Late Fusion con M4 excluido

12/12/2026. Dieciséis procedimientos completos y aceptados por el supervisor existente. Todos reciben palabras, caracteres, estilo y la misma matriz M4 cero, según la auditoría P02 realmente aceptada. No se rehabilita MBTI porque su resultado bruto anterior fuera mejor. El P03 adaptativo completo y sus ablaciones siguen siendo trabajo distinto.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional |
| --- | ---: | ---: | --- |
| Base | 28.97575 | — | — |
| F1 | 29.17796 | +0.20222 | [+0.10802; +0.29845] |
| F2 | 28.98783 | +0.01209 | [-0.10614; +0.12963] |
| F1-F2-selector | 28.98783 | +0.01209 | [-0.10614; +0.12963] |
| F0-global | 29.18079 | +0.20504 | [+0.11787; +0.29159] |
| F0-trait | 29.22666 | +0.25091 | [+0.16476; +0.33696] |
| base+F1-global | 28.98921 | +0.01346 | [-0.00938; +0.03624] |
| base+F1-trait | 29.00280 | +0.02705 | [-0.00483; +0.05813] |
| base+F2-global | 28.92181 | -0.05394 | [-0.13010; +0.02155] |
| base+F2-trait | 28.92514 | -0.05061 | [-0.12496; +0.02217] |
| base+F1-F2-selector-global | 28.92181 | -0.05394 | [-0.13010; +0.02155] |
| base+F1-F2-selector-trait | 28.92514 | -0.05061 | [-0.12496; +0.02217] |
| base+F0-global-global | 28.98199 | +0.00624 | [-0.00868; +0.02089] |
| base+F0-global-trait | 28.99850 | +0.02275 | [-0.00133; +0.04822] |
| base+F0-trait-global | 28.97887 | +0.00312 | [-0.00188; +0.00786] |
| base+F0-trait-trait | 29.00569 | +0.02994 | [+0.00272; +0.05742] |

Kernel F2, con RBF de estilo, obtiene 28,98783 individualmente frente a 29,18079 de Late Fusion global: diferencia −0,19296, IC condicional [−0,29458; −0,08479]. Su adición global al ensemble obtiene 28,92181 frente a 28,97575 del base; diferencia −0,05394, IC [−0,13010; +0,02155]. La primera comparación favorece descriptivamente F2; la segunda no demuestra mejora independiente del ensemble. La adición F2 global frente a la adición de Late global cambia −0,06018, IC [−0,12984; +0,01061]. No se escoge una familia ni un modo final a partir de estos resultados.

Los 36 candidatos lineales F1, 72 RBF F2 y selector de 108 configuraciones son los originales. Se conservan Late global y por rasgo, los cinco componentes individuales y sus diez complementos. F2 y el selector interno producen las mismas predicciones en este bloque; no son réplicas independientes. Se retienen todos los resultados negativos.

Cada procedimiento conserva los cinco folds externos y tres internos originales, las 6404 etiquetas observadas y 36 ausentes, y los ceros válidos. La fusión utiliza predicciones de ramas completamente afinadas sin sus filas de calibración. TFIDF, vocabulario, IDF, normalización, cuantiles, mediana de distancia RBF, escala de traza, alphas y pesos se ajustan solo en el entrenamiento correspondiente. M4 cero es una exclusión de fuente previamente decidida, no una imputación de personalidad o una decisión derivada de RMSE.

Se verificaron los 16 procedimientos y 80 predicciones externas con sus máscaras, 50 fusiones y 300 crossfits completos de ramas. Además se reconstruyeron 40 contextos reales de pesos Late Fusion de los entrenamientos externos y meta, con 480 crossfits de sus cuatro ramas, pesos y predicciones exactos. Los verificadores no ajustaron nuevos regresores. Las dos pruebas sintéticas comprueban esa reconstrucción y el rechazo de pesos alterados; no constituyen resultados predictivos reales. No se inicializó CUDA ni se generaron embeddings o respuestas LLM.

Se exportan 15 contrastes frente al base y 18 comparaciones Kernel/Late. Los intervalos usan 2000 remuestreos pareados por autor, semilla 20261125 y máscaras originales; condicionan en OOF fijas, sin repetir todo el entrenamiento ni corregir multiplicidad o selección adaptativa. Son resultados exploratorios, no confirmación independiente del mínimo externo.

Los artefactos completos compatibles se reutilizaron para el núcleo activo después de comprobar ocho identidades de procedimientos exactas: tres kernels, cuatro ramas Late y su fusión interna. Se crearon 19829 enlaces a archivos completos y se conservaron sin sobrescribir los 92001 ya presentes. Las claves originales de features/fit/valid/seed/y/mask/geometry/alpha no se reescribieron. El supervisor, código de evaluación y proceso activo no se modificaron; tampoco se reiniciaron por timeout de observación. Esto mejora la reutilización disponible, pero no se afirma una aceleración total medida del estudio.

Artefactos: `matched_kernel_zero_mbti_v8/kernels_zero_mbti.json`, sus 16 informes/predicciones, `actual_late_context_checks.json`, `kernel_zero_M4_paired_uncertainty_v8.json`, `kernel_zero_M4_vs_late_uncertainty_v8.json` y la revisión `matched_kernel_zero_MBTI_v8`. El agregado tiene 459 filas con controles y versiones repetidos; no 459 estudios independientes. Los recursos de la fase son compartidos con el núcleo activo y no representan el coste exclusivo de este contraste.
