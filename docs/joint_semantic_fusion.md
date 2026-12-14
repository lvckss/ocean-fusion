# Fusión semántica conjunta

Salidas: `experiments/results/joint_semantic_fusion_v1/`. Se reutilizan las
predicciones de `semantic_mil_v1` y los artefactos v3. No se cargan embeddings,
no se entrena ningún modelo base y no se usan etiquetas de test.

```sh
uv run python -m unittest discover -s tests -p test_joint_fusion.py -v
uv run python -m experiments.joint_fusion.run
uv run python -m experiments.joint_fusion.compare_references
```

Las cinco ramas son LUAR Ridge, Shared, HTSA, MLP y Qwen3 Shared. Se evalúan dos
bases: el ensemble original TF-IDF + estilometría, para ablaciones sin componentes
ocultos, y la fusión previa que ya incluye LUAR Shared. La base mantiene las
proporciones que aprendió en cada train externo.

Cada base tiene 17 subconjuntos, con pesos globales o por rasgo: 68 variantes.
Incluyen aportes individuales, las cinco ramas juntas, leave-one-out con reajuste
de todos los pesos, y los controles Shared + cada rama y Shared + Ridge + HTSA.
En la base que ya incluye Shared, quitar su columna adicional no elimina Shared
dentro de esa base; se reportan también los pesos efectivos expandidos.

Se mantienen los cinco folds, las máscaras, las semillas y los autores. Cada peso
se ajusta usando únicamente calibración local de su train externo. Se comprueban
hashes de etiquetas de fit, identidad de autores, selección interna de candidatos,
meta-folds y reproducción de predicciones anteriores. El OOF global solo evalúa.
Los pesos tienen restricciones no negativas y suma uno; no hay intercepto ni
hiperparámetros de fusión. Se minimiza la media de cinco MSE con máscaras
independientes. El problema pequeño se resuelve exactamente enumerando soportes
y verificando optimalidad KKT.

Los artefactos seleccionados y las bases ya combinadas son diseños de entrenamiento
meta; su error de calibración después de seleccionar no es una nueva evaluación
independiente. La evaluación reportada siempre procede del fold externo intacto.
Las familias se fijaron tras inspeccionar OOF previo: la comparación es exploratoria
condicionada a esa selección histórica, aunque ningún peso ve etiquetas externas.

`metrics.csv` contiene RMSE medio, global y por rasgo. `weights_direct_final.csv`
contiene el refit de pesos para todo train; los pesos OOF están en
`weights_direct.csv`. `weights_effective*.csv` expande las bases compuestas.
`weight_stability*.csv` recoge media, DE, rango y folds con peso positivo.
`htsa_ablations.csv` y `paired_comparisons.csv` usan diferencias candidato menos
referencia: valores negativos favorecen al candidato. Cada ablación reajusta los
pesos restantes. El bootstrap conserva el autor con sus cinco rasgos y mantiene
los tamaños de fold; condiciona a los modelos OOF ya ajustados.

`equivalence_verification.json` demuestra que las cinco fusiones individuales
anteriores se reproducen hasta redondeo numérico y conserva los priors por fold
de autores sin texto. `run_manifest.json` registra protocolo, código y hashes;
se comprueba al final que ninguna fuente anterior cambió. El informe principal es
`REPORT.md`. El suplemento `COMPARISON_TO_CURRENT.md` compara ambas bases conjuntas
contra la referencia previa más fuerte, sin volver a ajustar modelos.
