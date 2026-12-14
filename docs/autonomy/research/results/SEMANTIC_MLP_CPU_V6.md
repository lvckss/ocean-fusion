# Medias semánticas con el MLP original en CPU

12/12/2026. Trece procedimientos completos y aceptados por el supervisor existente, con los cuatro encoders originales y sus embeddings/momentos ya disponibles. No se regeneraron embeddings ni se implementó ROME.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional |
| --- | ---: | ---: | --- |
| Base | 28.97575 | — | — |
| big5_mpnet-mean_mlp | 30.06825 | +1.09250 | [+0.90025; +1.30311] |
| mpnet-mean_mlp | 30.05418 | +1.07843 | [+0.89659; +1.26484] |
| luar-mean_mlp | 29.56394 | +0.58819 | [+0.38786; +0.79933] |
| qwen3-mean_mlp | 29.99027 | +1.01452 | [+0.82715; +1.21707] |
| base+big5_mpnet-mean_mlp-global | 28.99246 | +0.01671 | [+0.00448; +0.02855] |
| base+big5_mpnet-mean_mlp-trait | 29.00760 | +0.03185 | [+0.01013; +0.05488] |
| base+mpnet-mean_mlp-global | 28.99251 | +0.01676 | [+0.00461; +0.02934] |
| base+mpnet-mean_mlp-trait | 29.01898 | +0.04323 | [+0.01585; +0.07415] |
| base+luar-mean_mlp-global | 28.94079 | -0.03496 | [-0.10316; +0.03652] |
| base+luar-mean_mlp-trait | 28.94941 | -0.02634 | [-0.09676; +0.04831] |
| base+qwen3-mean_mlp-global | 29.00199 | +0.02625 | [+0.00968; +0.04452] |
| base+qwen3-mean_mlp-trait | 29.00718 | +0.03143 | [+0.00099; +0.06150] |

Los cuatro MLP individuales son peores que el ensemble base. Las dos adiciones LUAR presentan mejoras puntuales pequeñas, cuyos intervalos condicionales incluyen cero. Las adiciones de los otros tres encoders empeoran las estimaciones puntuales. Se conservan todos los negativos y las opciones de complementariedad; estos scores no eliminan encoders ni eligen arquitecturas o pesos para el híbrido final.

Se usa el SemanticMIL y semantic_fold originales: dos ajustes AdamW, hidden16, dropout0,2, máximo25 épocas, paciencia5 y parada en una reserva separada dentro del entrenamiento interno. Se mantienen los cinco folds externos, tres internos, máscaras y ceros válidos. La normalización usa los momentos de posts equilibrados por autor, aprendidos solo sobre el entrenamiento correspondiente. La réplica no vuelve a elegir configuración o épocas.

CPUFP32 es una variante de ejecución explícita, sin equivalencia numérica afirmada con CUDABF16. Los checkpoints y contextos incluyen el dispositivo y la identidad del adaptador; no se intercambian con los anteriores GPU. Estos controles tampoco equivalen al S0 del contenedor FeatureBags de pooling, cuya normalización opera sobre un vector derivado por autor.

La verificación real cubrió13 procedimientos,65 predicciones externas con sus máscaras,40 fusiones y240 crossfits completos de ramas. Se auditaron80 contextos y1.120 checkpoints reales: particiones internas, entrenamiento/parada, máscaras, priors, normalizadores, optimizador, épocas y semillas. Las tres pruebas de integración pasaron, incluida la detección de una máscara alterada y reproducción exacta entre procesos. La verificación no entrenó modelos; la auditoría de checkpoints tampoco ejecutó inferencia.

Los intervalos usan2.000 remuestreos pareados por autor con semilla20261125, condicionados en OOF fijas. No incluyen reentrenamiento, multiplicidad o corrección por selección adaptativa. Toda interpretación es exploratoria. No se usaron etiquetas de test, MBTI ni respuestas LLM. Los recursos globales/fase son compartidos y acumulados. Este bloque no completa P05 ni las arquitecturas Shared/HTSA.

Artefactos en `experiments/results/research_bigfive_v1/`:

- `semantic_mean_mlp_cpu_v6/mean_mlp.json`: evidencia aceptada y verificaciones reales.
- `semantic_mean_mlp_cpu_v6/actual_CPU_checkpoint_verification.json`: modelos y registros auditados.
- `semantic_mean_mlp_cpu_v6/reports/`: trece informes.
- `semantic_MLP_CPU_paired_uncertainty_v6.json`: doce contrastes condicionales.
- `scientific_results_v5.csv`:388 registros, con controles y versiones repetidos; no388 réplicas independientes.
