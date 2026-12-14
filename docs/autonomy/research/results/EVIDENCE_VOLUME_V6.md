# P08 E0: control de cantidad de publicaciones

12/12/2026. Cuatro procedimientos completos y aceptados por el supervisor existente, con los cinco folds externos originales y tres internos. Selección de siete alphas Ridge o cuatro ajustes CatBoost exclusivamente interna. Entradas originales: logaritmo del número de posts e indicador no vacío; sus valores y el orden de1611autores se comprobaron contra el corpus y el índice de embeddings. No se usaron respuestas LLM, embeddings nuevos ni etiquetas test.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional |
| --- | ---: | ---: | --- |
| Base | 28.97575 | — | — |
| E0 | 30.42059 | +1.44484 | [+1.26597; +1.62311] |
| base+E0-global | 28.97575 | +0.00000 | [+0.00000; +0.00000] |
| base+E0-trait | 28.99366 | +0.01791 | [+0.00742; +0.02893] |

El control no mejora al ensemble: la fusión global reproduce exactamente el base y la fusión por rasgo empeora. Se conservan el modelo individual y ambas fusiones. Este control separará el aporte de las futuras evidencias psicológicas del simple volumen de texto; no completa P08 E1/E2, su auditoría ni el híbrido final.

La verificación reconstruyó10fusiones externas desde60crossfits completos de ramas reajustadas, con NoNewFits. Comprobó20predicciones externas, máscaras originales,6404etiquetas observadas y hashes de predicciones/recibos. Los cuatro procedimientos entrenaron modelos; el cero de ajustes nuevos corresponde solo al verificador. Los recursos guardados son acumulados compartidos.

Los intervalos usan2000remuestreos pareados por autor, semilla20261125 y máscaras. Son condicionales a OOF fijo, sin reajustes completos ni corrección por multiplicidad o selección adaptativa. Scores exclusivamente descriptivos/exploratorios; no seleccionan pesos ni un ganador final.

Artefactos: `evidence_volume_v6/evidence_volume.json`, cuatro informes/predicciones y `evidence_volume_paired_uncertainty_v6.json`.
