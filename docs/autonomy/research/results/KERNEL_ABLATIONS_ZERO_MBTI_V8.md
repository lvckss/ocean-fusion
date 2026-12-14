# Ablaciones Kernel/Late con M4 excluido

12/12/2026. Treinta y siete procedimientos completos y aceptados por el supervisor existente. Se retiran por separado palabras, caracteres, estilo y MBTI, conservando el selector Kernel F1/F2 y ambos modos Late, sus rendimientos individuales y sus dos complementos fijos al ensemble original. La referencia son los 16 procedimientos con M4 cero realmente aceptados, nunca el antiguo MBTI bruto.

| Bloque retirado | Procedimiento | Individual | Base + global | Base + por rasgo | Δ individual frente al completo | IC 95 % condicional Δ |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| words | kernel | 29.17855 | 28.97405 | 28.99675 | +0.19072 | [+0.11349; +0.26962] |
| words | late-global | 29.35567 | 28.97664 | 29.00068 | +0.17488 | [+0.10542; +0.24572] |
| words | late-trait | 29.36117 | 28.97575 | 29.00736 | +0.13451 | [+0.06567; +0.20213] |
| chars | kernel | 28.98470 | 28.89853 | 28.93195 | -0.00314 | [-0.07365; +0.06115] |
| chars | late-global | 29.18792 | 28.98082 | 28.99142 | +0.00713 | [-0.03499; +0.05149] |
| chars | late-trait | 29.21175 | 28.98047 | 29.00542 | -0.01491 | [-0.06650; +0.03762] |
| style | kernel | 29.17739 | 28.98709 | 28.99753 | +0.18956 | [+0.09339; +0.28476] |
| style | late-global | 29.16724 | 28.98247 | 28.99206 | -0.01356 | [-0.03877; +0.01104] |
| style | late-trait | 29.19609 | 28.98187 | 28.99380 | -0.03057 | [-0.06818; +0.00210] |
| mbti | kernel | 28.98007 | 28.91754 | 28.92757 | -0.00776 | [-0.03510; +0.01920] |
| mbti | late-global | 29.18079 | 28.98202 | 28.99893 | +0.00000 | [-0.00000; +0.00000] |
| mbti | late-trait | 29.21185 | 28.97904 | 28.99853 | -0.01482 | [-0.02970; -0.00047] |

Retirar palabras empeora los tres modelos individuales: +0,19072 Kernel, +0,17488 Late global y +0,13451 Late por rasgo, con intervalos condicionales por encima de cero. Retirar estilo empeora Kernel +0,18956, IC [0,09339; 0,28476]; para Late las diferencias individuales son menores y sus intervalos incluyen cero. No se convierte esta observación externa en selección de características.

Retirar caracteres cambia el Kernel individual −0,00314, IC [−0,07365; 0,06115]. Su complemento global obtiene el menor RMSE descriptivo del bloque, 28,89853. No se selecciona esa retirada como configuración final. Se conservan todos los resultados y ambos modos de complementariedad.

MBTI ya está excluido en todos los experimentos por la decisión P02 previa: M4 es una matriz cero de 1611×32. Retirar ese bloque no mide la aportación de información MBTI. La renormalización de los pesos de kernels modifica la escala y regularización efectiva; una rama Ridge con entradas cero también puede producir un prior de entrenamiento y afectar la fusión. Por ello, diferencias como −0,00776 Kernel o −0,01482 Late por rasgo no son evidencia psicológica de MBTI. Late global coincide exactamente con su control completo al retirar esa rama. No se rehabilita la fuente que no superó la auditoría.

Cada procedimiento conserva los cinco folds externos y tres internos originales, 1288 autores, 6404 etiquetas observadas y 36 ausentes, con ceros válidos. Los candidatos y renormalización de pesos son los originales. Vocabulario, IDF, normalización, cuantiles, mediana RBF, escala de traza, alphas y pesos se ajustan solo con el entrenamiento correspondiente. Las fusiones predicen su calibración mediante ramas completamente afinadas sin esas filas. Ninguna etiqueta test ni OOF externa interviene en la selección.

La verificación comprobó 185 predicciones/máscaras externas, 120 fusiones con 720 referencias de crossfits completos y 160 contextos de pesos Late con 1440 referencias de crossfits de sus tres ramas. Reconstruyó ámbitos, pesos y predicciones exactos sin ajustar regresores. Durante la ejecución se reutilizaron cachés compatibles y se calcularon los ajustes que faltaban. No se inicializó CUDA ni se regeneraron embeddings o respuestas LLM. Los recursos acumulados son compartidos con el núcleo activo y otros bloques; no representan el coste exclusivo de estas ablaciones.

Se exportan 36 contrastes frente al base y 60 controles: las 36 retiradas frente a sus procedimientos completos y 24 comparaciones Kernel/Late bajo la misma retirada y modalidad de complemento. Los 2000 remuestreos pareados por autor, semilla 20261125 y máscaras originales condicionan en OOF fijas; no reentrenan ni corrigen multiplicidad o selección adaptativa. Son resultados exploratorios, no confirmación independiente del mínimo externo.

Artefactos: `matched_kernel_ablations_zero_mbti_v8/ablations_zero_mbti.json`, sus 37 informes y predicciones, `actual_all_late_ablations_checks.json`, `kernel_ablations_zero_M4_paired_uncertainty_v8.json` y `kernel_ablations_zero_M4_controls_uncertainty_v8.json`. El agregado tiene 588 filas con versiones y controles repetidos. Este bloque independiente no completa el P03 adaptativo, P04 ni la consolidación formal posterior.
