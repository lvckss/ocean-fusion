# Híbrido conjunto CPU de 28 ramas

12/12/2026. Los 92 procedimientos están completos y aceptados por el supervisor existente en `joint_cpu_v10_certificate`. Se conservan V8 y V9, rechazados por omisiones de evidencia en el JSON, y todos sus resultados. No hubo fallos de entrenamiento ni se cambiaron modelos, datos, evaluación o límites para obtener la aceptación.

Se fijaron todas las ramas CPU disponibles de estas familias antes de ejecutar la comparación: ensemble original; cinco Kernel/Late con M4 cero; ocho semánticas (cuatro encoders, Ridge y MLP); ocho poolings LUAR (S0–S3, Ridge y MLP); y seis familias/control Q1 BFI-2. Las arquitecturas individuales no filtran admisión. Los dos modos de fusión son procedimientos separados. Es una nueva comparación exploratoria tras investigaciones previas; no completa el híbrido formal con atención GPU, ROME, evidencias ni P10.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional |
| --- | ---: | ---: | --- |
| Base | 28.97575 | — | — |
| joint-global | 28.87497 | -0.10077 | [-0.19418; -0.00343] |
| joint-trait | 28.94836 | -0.02739 | [-0.12155; +0.07168] |
| without-group-kernel-global | 28.95277 | -0.02298 | [-0.09930; +0.05574] |
| without-group-kernel-trait | 29.04005 | +0.06430 | [-0.02444; +0.15611] |
| without-group-semantic-global | 28.87182 | -0.10393 | [-0.19643; -0.00711] |
| without-group-semantic-trait | 28.93408 | -0.04167 | [-0.13261; +0.05347] |
| without-group-pooling-global | 28.88555 | -0.09020 | [-0.18495; +0.00607] |
| without-group-pooling-trait | 28.94842 | -0.02733 | [-0.11726; +0.06437] |
| without-group-questionnaire-global | 28.86815 | -0.10760 | [-0.20128; -0.00780] |
| without-group-questionnaire-trait | 28.91981 | -0.05594 | [-0.14842; +0.04125] |

La fusión global completa obtiene 28,87497 frente a 28,97575 del base: diferencia −0,10077, IC condicional [−0,19418; −0,00343]. El mínimo descriptivo entre los 92 procedimientos es 28,86815 al retirar el grupo cuestionario en modo global. Su diferencia frente al conjunto completo es −0,00683, IC [−0,01900; +0,00487]. No se escoge ese subconjunto como modelo final ni se presenta el mínimo externo como una estimación independiente.

Retirar el grupo Kernel/Late empeora la fusión global +0,07779, IC [0,01404; 0,14271], y la fusión por rasgo +0,09169, IC [0,03613; 0,14834]. Son contrastes exploratorios condicionales de grupo; no identifican un efecto causal de una representación. Los otros grupos globales tienen intervalos de diferencia que incluyen cero. Retirar cuestionarios en modo por rasgo cambia −0,02854, IC [−0,05116; −0,00662]. Se conservan ambas modalidades y todas las ramas, sin eliminar familias por estos OOF.

Los 92 procedimientos incluyen 28 individuales, dos fusiones completas, ocho retiradas de grupos y 54 retiradas de una rama, con reajuste interno de pesos. Hay 77 hashes de predicciones distintos: controles repetidos, columnas duplicadas y pesos cero pueden producir resultados idénticos. No son 92 estudios ni 77 réplicas independientes; los pesos sobre columnas duplicadas tampoco identifican aportaciones únicas.

Cada caso mantiene los cinco folds externos originales y tres internos, 1288 autores, 6404 etiquetas observadas y 36 ausentes; los ceros son válidos. Para aprender pesos se predice cada fila de calibración con una rama cuyo ajuste completo y selección interna excluyen esa fila. No se sustituyen esas predicciones por calibraciones de candidatos seleccionados con todo el entrenamiento externo. Imputación, vocabulario, IDF, normalización, cuantiles, RBF, hiperparámetros, épocas y priors pertenecen a los entrenamientos correspondientes. Ninguna etiqueta test ni OOF externa optimiza el procedimiento.

Se reutilizaron 560 contextos completos de primitivas, con 33260 accesos redundantes evitados por memoización local de la misma identidad, valores/máscaras de entrenamiento, filas de predicción y semilla. No hubo nuevos ajustes primitivos, respuestas LLM, embeddings ni CUDA. Los pesos conjuntos sí se aprendieron dentro de cada entrenamiento externo. Se reconstruyeron 320 contextos de pesos y 25260 referencias de crossfits de ramas, y se verificaron las 460 predicciones/máscaras externas. La auditoría profunda reconstruyó 160 contextos CPU y 2240 referencias de checkpoints, incluidos normalizadores, máscaras train/stop, selección de optimizador/épocas y réplicas. Las referencias incluyen reutilización, no entrenamientos independientes nuevos.

Las dos pruebas ejecutadas cubren fusión de más de ocho ramas, conservación de grupos/ramas débiles, aislamiento de la caché ante cambios en etiquetas de entrenamiento, exclusión de filas y rechazo de pesos alterados. El certificado publica resultados de pruebas y cifras de recursos explícitos, además de hashes. P05 registró cero GPU y un desglose de disco de 1617687301 bytes, 1,50659 GiB de sus 4 GiB; se preservaron el origen y gasto acumulado. Los comandos numéricos originales duraron 146,095 y 66,582 segundos; las certificaciones posteriores reejecutaron verificación sin entrenar. El ledger es compartido con otras tareas y no representa el coste exclusivo del modelo.

Se exportan los 91 contrastes frente al base y 94 contrastes de ablaciones/modalidad completos. Usan 2000 remuestreos pareados por autor, semilla 20261125 y máscaras originales, condicionados a OOF fijas. No repiten el entrenamiento ni corrigen multiplicidad o selección adaptativa. Los intervalos no autorizan elegir un ganador con OOF.

Artefactos: `joint_cpu_v10_certificate/joint_cpu.json`, sus 92 informes/predicciones, `actual_all_joint_checks.json`, `actual_CPU_native_checks.json`, `joint_CPU_all28_paired_uncertainty_v10.json` y `joint_CPU_all28_ablations_uncertainty_v10.json`. El agregado tiene 551 filas con versiones y controles repetidos. Los planes y revisiones V8/V9/V10 registran explícitamente sus hashes y rechazos; el supervisor permanece intacto.

Todos los resultados individuales:

| Rama | RMSE medio |
| --- | ---: |
| base | 28.97575 |
| kernel/F1 | 29.17796 |
| kernel/F2 | 28.98783 |
| kernel/F1-F2-selector | 28.98783 |
| kernel/F0-global | 29.18079 |
| kernel/F0-trait | 29.22666 |
| semantic/big5_mpnet-mean_ridge | 29.93820 |
| semantic/mpnet-mean_ridge | 30.00959 |
| semantic/luar-mean_ridge | 29.35725 |
| semantic/qwen3-mean_ridge | 29.84280 |
| semantic/big5_mpnet-mean_mlp | 30.06825 |
| semantic/mpnet-mean_mlp | 30.05418 |
| semantic/luar-mean_mlp | 29.56394 |
| semantic/qwen3-mean_mlp | 29.99027 |
| pooling/S0-ridge | 29.32168 |
| pooling/S1-ridge | 30.06103 |
| pooling/S2-ridge | 29.38248 |
| pooling/S3-ridge | 29.38294 |
| pooling/S0-mlp | 29.65537 |
| pooling/S1-mlp | 30.28775 |
| pooling/S2-mlp | 29.62709 |
| pooling/S3-mlp | 29.52187 |
| questionnaire/bfi2-60-ridge | 30.45921 |
| questionnaire/bfi2-60+U-ridge | 29.43673 |
| questionnaire/bfi2-60-catboost | 30.52997 |
| questionnaire/bfi2-60+U-catboost | 29.48017 |
| questionnaire/Q1-BFI2-selector | 29.51172 |
| questionnaire/coverage-control | 30.42057 |
