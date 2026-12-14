# Texto autodescriptivo y control de longitud: resultado exploratorio

12 de diciembre de 2026. Siete procedimientos completos y aceptados por el
supervisor existente en `autodesc_text_independent_v8_certificate`. El ajuste
original pertenece a V7; V8 volvió a verificar los artefactos y aportó las
pruebas numéricas que faltaban en la evidencia. No es una réplica independiente.

Se comparó texto elegido con una expresión autodescriptiva congelada y un
control determinista de longitud. Ambos usan los mismos autores, máscaras y
cinco folds externos originales; tres folds internos seleccionan la
regularización. Vocabulario, filtrado e IDF se aprenden en cada entrenamiento.
Las fusiones global y por rasgo son procedimientos separados, con pesos
aprendidos de predicciones de ramas completamente ajustadas mediante
cross-fitting dentro del entrenamiento. No se optimizó con OOF externo.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional de la diferencia |
| --- | ---: | ---: | --- |
| Base | 28,97575 | — | — |
| Texto autodescriptivo | 29,28180 | +0,30605 | [0,17370; 0,44575] |
| Texto de control | 29,62283 | +0,64708 | [0,50849; 0,78404] |
| Base + autodescriptivo, global | 28,98217 | +0,00642 | [−0,04064; 0,05698] |
| Base + autodescriptivo, por rasgo | 29,00014 | +0,02439 | [−0,03012; 0,08211] |
| Base + control, global | 28,98045 | +0,00470 | [−0,00017; 0,00994] |
| Base + control, por rasgo | 29,00722 | +0,03147 | [0,01159; 0,05086] |

La diferencia individual entre selección autodescriptiva y control es
−0,34104, con intervalo condicional [−0,49564; −0,18049]. Este contraste sugiere
señal en la selección, pero ninguno de los dos modelos individuales supera
al ensemble base y ninguna adición mejora su estimación puntual. Se retienen
las seis alternativas y su complementariedad; estos resultados no provocan
un descarte por RMSE individual ni una selección del ganador externo.

Los intervalos usan 2.000 remuestreos pareados por autor, semilla 20261125 y
máscaras originales. Condicionan en predicciones OOF ya fijadas: no incluyen
reentrenamiento, corrección por comparaciones múltiples ni la selección
adaptativa entre experimentos. No son evidencia confirmatoria de una elección
posterior. Las etiquetas de test no se consultaron.

La reutilización de conteos sin filtrar y posiciones de primera aparición
conserva exactamente el orden CSR y las operaciones float32 de referencia.
Cuatro comparaciones numéricas de las vistas completas en el fold externo 0
y cuatro pruebas ejecutadas verificaron esa optimización. La evaluación
predictiva sí abarca los cinco folds, con 35 comprobaciones de particiones,
objetivos y máscaras, y 20 fusiones verificadas mediante 120 crossfits de
ramas. Se conservaron los intentos incompatibles y los fallos de revisión.

La selección textual no demuestra atribución psicológica correcta. Este bloque
independiente tampoco completa P04 ni sustituye su auditoría y su integración
con las fases anteriores.

Artefactos en `experiments/results/research_bigfive_v1/`:

- `autodesc_text_independent_v8_certificate/autodesc_text.json`: evidencia aceptada.
- `autodesc_text_independent_v8_certificate/reports/`: siete informes completos.
- `autodesc_text_paired_uncertainty_v5.json`: todos los contrastes e intervalos.
- `count_document_equivalence_v5.json`: equivalencia numérica de las cuatro vistas.
- `scientific_results_v5.csv`: resultados descriptivos, conservando versiones y controles repetidos.
