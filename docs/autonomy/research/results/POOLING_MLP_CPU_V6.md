# Pooling LUAR con el MLP original en CPU

12/12/2026. Trece procedimientos completos y aceptados por el supervisor existente. Se reutilizan los embeddings LUAR y sus momentos; no se generan representaciones nuevas. S0 usa media, S1 desviación, S2 ambas y S3 añade logaritmo del número de posts e indicador de autor no vacío.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional |
| --- | ---: | ---: | --- |
| Base | 28.97575 | — | — |
| S0-mlp | 29.65537 | +0.67962 | [+0.49897; +0.88281] |
| S1-mlp | 30.28775 | +1.31200 | [+1.10119; +1.52856] |
| S2-mlp | 29.62709 | +0.65135 | [+0.45813; +0.85000] |
| S3-mlp | 29.52187 | +0.54612 | [+0.34592; +0.74991] |
| base+S0-mlp-global | 28.95919 | -0.01655 | [-0.06847; +0.04117] |
| base+S0-mlp-trait | 28.97970 | +0.00395 | [-0.05308; +0.06492] |
| base+S1-mlp-global | 28.99639 | +0.02064 | [+0.00807; +0.03270] |
| base+S1-mlp-trait | 28.99701 | +0.02126 | [+0.00285; +0.03955] |
| base+S2-mlp-global | 28.96440 | -0.01135 | [-0.06978; +0.05122] |
| base+S2-mlp-trait | 28.97424 | -0.00151 | [-0.06565; +0.06411] |
| base+S3-mlp-global | 28.90046 | -0.07529 | [-0.13256; -0.01964] |
| base+S3-mlp-trait | 28.92183 | -0.05392 | [-0.11502; +0.00663] |

El MLP S3 individual obtiene29,52187, peor que el ensemble base. Su adición global obtiene28,90046: diferencia−0,07529 e intervalo condicional[−0,13256;−0,01964]. Este resultado muestra por qué se evalúa complementariedad aunque un modelo individual resulte peor. Se retienen los cuatro MLP y sus ocho fusiones; estos scores no seleccionan pesos ni un ganador final.

Los intervalos usan2.000 remuestreos pareados por autor, semilla20261125 y máscaras originales. Condicionan en predicciones OOF fijas; no repiten todo el entrenamiento ni corrigen multiplicidad o selección adaptativa. El contraste global S3 tiene intervalo condicional por debajo de cero, pero no es confirmación independiente de haber seleccionado S3 tras observar múltiples experimentos.

Cada experimento conserva cinco folds externos originales y tres internos. El entrenador SemanticMIL original selecciona entre los dos ajustes AdamW históricos, ancho16 y dropout0,2; la parada usa un subconjunto separado del entrenamiento interno, máximo25 épocas y paciencia5. La réplica conserva configuración y épocas con su semilla prefijada. Normalización, priors, selección y pesos se aprenden solo en el entrenamiento correspondiente. Ceros válidos y etiquetas ausentes se conservan; no se eliminan autores.

La ejecución CPUFP32 se distingue de CUDABF16. No se afirma equivalencia numérica entre ambos ni se reutilizan sus checkpoints o contextos de forma intercambiable. Se reutilizan los embeddings y los momentos existentes; las entradas de pooling siguen el contenedor FeatureBags original de una observación por autor.

La verificación real cubrió65 predicciones externas con sus máscaras,40 diseños de fusión y240 crossfits completos de ramas reajustadas. Además reconstruyó80 contextos nativos y comprobó1.120 checkpoints CPU: etiquetas y máscaras de entrenamiento/parada, normalizadores, priors, splits internos, optimizador seleccionado, épocas y reglas de semilla de la réplica. El verificador no entrenó modelos; la auditoría de checkpoints tampoco ejecutó inferencia. Las tres pruebas de integración incluyeron el rechazo de una máscara de checkpoint alterada y reproducción exacta entre procesos.

No se usaron etiquetas de test, MBTI ni respuestas LLM. Los recursos de la fase y globales son acumulados y compartidos, no un coste aislado de este trabajo. Este bloque independiente no completa la integración P06 con el híbrido P05.

Artefactos en `experiments/results/research_bigfive_v1/`:

- `pooling_mean_mlp_cpu_v6/mean_mlp.json`: evidencia aceptada y verificaciones reales.
- `pooling_mean_mlp_cpu_v6/actual_CPU_checkpoint_verification.json`: registros verificables de los modelos.
- `pooling_mean_mlp_cpu_v6/reports/`: trece informes.
- `pooling_MLP_CPU_paired_uncertainty_v6.json`: los doce contrastes condicionales.
- `scientific_results_v5.csv`:375 registros descriptivos, con versiones y controles repetidos; no375 réplicas independientes.
