# Estilo RBF: resultado independiente de P04

12/12/2026. Los cuatro procedimientos terminaron y fueron aceptados por el
supervisor existente en `style_rbf_independent_v6`. Se usaron exclusivamente
las variables de estilo originales C0, sin MBTI ni respuestas LLM. La rejilla
de siete alphas y dos gammas estaba prevista en P04 antes de estos resultados.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional de la diferencia |
| --- | ---: | ---: | --- |
| Ensemble base | 28,97575 | — | — |
| Estilo RBF | 29,48991 | +0,51417 | [0,33483; 0,69895] |
| Base + estilo RBF, global | 28,96864 | −0,00711 | [−0,05667; 0,04655] |
| Base + estilo RBF, por rasgo | 29,01038 | +0,03463 | [−0,02201; 0,09209] |

La adición global tiene una mejora puntual pequeña y su intervalo incluye
cero. Se conservan también el procedimiento individual y la fusión por rasgo;
el rendimiento individual no constituye una regla de descarte. Estas métricas
no seleccionan componentes ni pesos para el modelo final.

Se mantienen los cinco folds externos y las máscaras originales. Los tres
folds internos seleccionan alpha/gamma; escalado, mediana RBF y pesos se ajustan
solo con el entrenamiento correspondiente. Los dos tipos de fusión son
contrastes separados. El verificador comprobó las diez fusiones externas y
60 crossfits completos de ramas ajustadas, reproduciendo sus predicciones
exactamente sin entrenar regresores durante esa comprobación. Se verificaron
las 20 particiones externas de los cuatro procedimientos y sus 6.404 etiquetas
observadas. La ejecución fue en CPU sin inicializar CUDA.

Los intervalos proceden de 2.000 remuestreos pareados por autor, semilla
20261125, condicionados en las predicciones OOF fijas. No incluyen repetición
del entrenamiento ni corrección por multiplicidad o selección adaptativa.
Son resultados exploratorios, sin etiquetas de test. Las versiones y controles
repetidos del registro global no representan réplicas independientes.

Este contraste no sustituye la auditoría ni la integración completa P04.
Los recursos globales/P04 se comparten con otros trabajos y no son una medida
aislada del coste de este experimento.

Evidencia en `experiments/results/research_bigfive_v1/`:

- `style_rbf_independent_v6/style_rbf.json`: recibo aceptado y verificaciones reales.
- `style_rbf_independent_v6/reports/`: cuatro informes completos.
- `style_rbf_paired_uncertainty_v6.json`: los tres contrastes pareados.
- `scientific_results_v5.csv`: resultados descriptivos, conservando los negativos.
