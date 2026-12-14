# BFI-2 directo: comparación Ridge/CatBoost completada

12/12/2026. Los 19 procedimientos están completos y aceptados por el supervisor existente. Se conservan las 44 configuraciones de Q1 BFI-2, cinco folds externos originales, tres internos, 1288 autores, 6404 etiquetas observadas y 36 ausentes. Las respuestas inferidas son representaciones de texto, no autoinformes reales ni validación psicológica.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional |
| --- | ---: | ---: | --- |
| Base | 28.97575 | — | — |
| bfi2-60-ridge | 30.45921 | +1.48346 | [+1.30151; +1.66468] |
| bfi2-60+U-ridge | 29.43673 | +0.46098 | [+0.30992; +0.61950] |
| bfi2-60-catboost | 30.52997 | +1.55422 | [+1.36962; +1.75052] |
| bfi2-60+U-catboost | 29.48017 | +0.50442 | [+0.31895; +0.68909] |
| Q1-BFI2-selector | 29.51172 | +0.53597 | [+0.36097; +0.70681] |
| coverage-control | 30.42057 | +1.44482 | [+1.26595; +1.62308] |
| base+bfi2-60-ridge-global | 28.97575 | +0.00000 | [+0.00000; +0.00000] |
| base+bfi2-60-ridge-trait | 28.99599 | +0.02024 | [+0.00933; +0.03178] |
| base+bfi2-60+U-ridge-global | 28.98139 | +0.00564 | [-0.04107; +0.05458] |
| base+bfi2-60+U-ridge-trait | 29.00254 | +0.02679 | [-0.02482; +0.07679] |
| base+bfi2-60-catboost-global | 28.97575 | +0.00000 | [+0.00000; +0.00000] |
| base+bfi2-60-catboost-trait | 28.99691 | +0.02116 | [+0.00004; +0.04285] |
| base+bfi2-60+U-catboost-global | 28.96374 | -0.01201 | [-0.07327; +0.04719] |
| base+bfi2-60+U-catboost-trait | 28.98043 | +0.00468 | [-0.06306; +0.06811] |
| base+Q1-BFI2-selector-global | 28.99577 | +0.02002 | [-0.03521; +0.07667] |
| base+Q1-BFI2-selector-trait | 29.01714 | +0.04139 | [-0.01791; +0.09942] |
| base+coverage-control-global | 28.97575 | +0.00000 | [+0.00000; +0.00000] |
| base+coverage-control-trait | 28.99366 | +0.01791 | [+0.00742; +0.02893] |

Los predictores de respuestas directas tienen mayor RMSE individual que el ensemble base. Añadir LUAR mejora sus resultados individuales. La fusión global base + BFI-2 + LUAR CatBoost obtiene 28,96374 frente a 28,97575 del base; diferencia −0,01201 e intervalo condicional [−0,07327; +0,04719]. Este contraste no acredita una mejora independiente. Las fusiones que devuelven exactamente el base y los resultados negativos se conservan.

Las 60 fusiones externas y sus 360 crossfits de ramas completas fueron verificados con NoNewFits: selección de ramas y pesos solo con entrenamiento. La carga auxiliar verifica 1288 archivos de autor aceptados y las firmas originales de generador, prompt, contexto, gramática y máscaras. Las 323 respuestas test se completaron separadamente y no entran en la CV. Ninguna etiqueta test se utiliza.

Intervalos: 2000 remuestreos pareados por autor, semilla 20261125 y máscaras originales, para los 18 contrastes. Condicionados a OOF fijo; no repiten ajustes ni corrigen multiplicidad o selección adaptativa. No seleccionan pesos, hiperparámetros ni un ganador final.

Este bloque autoriza continuar con la arquitectura ROME BFI-2 ya fijada por constructos. No completa P09 ni las comparaciones de los otros dos inventarios, ni la auditoría de soporte psicológico pendiente. Todos los cargos de recursos guardados son acumulados compartidos; no se atribuyen como coste exclusivo de Q1.

Artefactos: `q1_bfi2_first_v10/q1_bfi2.json`, sus 19 informes y predicciones, `Q1_BFI2_paired_uncertainty_v6.json`. Registro agregado: 407 filas con versiones y controles repetidos; no 407 experimentos independientes.
