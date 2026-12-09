# Baselines con el mismo protocolo y presentación

- `01_baseline_media.ipynb`: media de las etiquetas observadas por rasgo.
- `02_baseline_tfidf_ridge.ipynb`: TF-IDF de palabras/bigramas + cinco Ridge,
  con cinco folds externos y tres internos para elegir alpha por rasgo.
- `03_baseline_tfidf_chars_ridge.ipynb`: TF-IDF `char_wb` de caracteres 3–5
  + cinco Ridge, conservando mayúsculas y puntuación.
- `04_baseline_tfidf_words_chars_ridge.ipynb`: concatenación de palabras y
  caracteres, con peso fijo 0,5 por bloque, + cinco Ridge nuevos.
- `05_roberta_words_ridge.ipynb`: RoBERTa congelado + palabras + Ridge.
- `06_roberta_chars_ridge.ipynb`: RoBERTa congelado + caracteres + Ridge.
- `07_roberta_words_chars_ridge.ipynb`: RoBERTa congelado + palabras + caracteres + Ridge.

La serie v2 añade cinco experimentos en `notebooks/v2/`:

- `08_roberta_ridge.ipynb`: RoBERTa aislado, con el pooling y los 64 bloques anteriores, + Ridge.
- `09_late_fusion_tfidf_roberta.ipynb`: predicciones independientes de TF-IDF completo y RoBERTa, con un peso convexo por rasgo.
- `10_tfidf_words_chars_matched_ridge.ipynb`: mismo TF-IDF de palabras + caracteres y Ridge, limitando su texto a los bloques compartidos.
- `11_roberta_matched_ridge.ipynb`: RoBERTa + Ridge con esos mismos bloques compartidos.
- `12_late_fusion_matched.ipynb`: fusión tardía por rasgo de 10 y 11.

`13_roberta_block_budget_curve.ipynb` añade la curva de 8, 16, 32 y 64 bloques
por autor, reutilizando los embeddings individuales.

`14_mil_mean_linear.ipynb` y `15_mil_trait_attention_linear.ipynb` comparan
media uniforme con atención lineal por rasgo, usando las mismas cabezas y
los mismos 64 bloques congelados.

La serie 16–20 investiga información y representación sin añadir atención:

- `16_roberta_mean_std_ridge.ipynb`: media + desviación típica poblacional de los mismos 64 bloques, normalización L2 conjunta y Ridge.
- `17_roberta_individual_posts_ridge.ipynb`: hasta 64 posts completos por autor codificados independientemente, media por post y Ridge.
- `18_roberta_packed_posts_ridge.ipynb`: exactamente esos mismos tokens empaquetados en contextos de 512, manteniendo la media por post.
- `19_roberta_packed_blocks_ridge.ipynb`: misma inferencia empaquetada de 18, cambiando solo a media por bloque.
- `20_representation_diagnostics.ipynb`: RMSE por rasgo, correlaciones de residuos OOF, disponibilidad natural de bloques y consolidación de controles.

Todos utilizan las mismas particiones por autor y semilla `20261125`, máscaras
de etiquetas, tratamiento de autores sin texto, nombres de variables, fórmula
de RMSE y formato de tablas a tres decimales. Los notebooks guardan las salidas
de su ejecución para leer los resultados sin volver a entrenar.

Las ejecuciones guardadas de los notebooks 01–07 corresponden al preprocesado
v1 (`data/processed/`). El preprocesado actual v2 (`data/processed_v2/`) permite
menciones de inventarios y tests genéricos. Las versiones v2 de esos notebooks están en
`notebooks/v2/`, sus representaciones en `data/features_v2/` y sus resultados
en `data/baselines_v2/`. Conservan los mismos autores, folds, semillas, parámetros
y tablas para comparar el efecto del corpus sin sobrescribir v1.

## Experimentos con el corpus v2

Desde la raíz, las representaciones se preparan una vez:

```sh
uv run python -m features.tfidf --posts data/processed_v2/posts_clean.csv --output-dir data/features_v2/tfidf_full
uv run python -m features.roberta --offline --posts data/processed_v2/posts_clean.csv --blocks-dir data/features_v2/roberta_blocks_64x512 --output-dir data/features_v2/roberta_frozen --batch-size 64
```

Para generar los notebooks si todavía no existen y ejecutarlos en orden:

```sh
uv run python -m baselines.create_corpus_v2_notebooks
uv run python baselines/execute_notebooks.py notebooks/v2/*.ipynb
uv run python -m baselines.export_metrics
```

El generador rechaza sobrescribir notebooks existentes. El exportador verifica
las métricas a partir de las predicciones OOF, reúne las cuatro tablas comunes
de los siete modelos y compara v2 con v1, tanto en el resumen como por rasgo.
`data/baselines_v2/metricas_todos_modelos.zip` incluye las métricas, búsquedas
de alpha y metadatos, junto con los manifiestos de las fuentes y representaciones.
Los scores son de validación OOF, no del test sin etiquetas.
La serie v2 también utiliza todo el corpus en TF-IDF y hasta 64 bloques por
autor en RoBERTa; no cambia al muestreo de 2.000 posts.

`tiempo_s` mide la ejecución interna de cada notebook y depende de las cachés
disponibles. Las extracciones previas tienen sus propios tiempos en los
manifiestos; no es una comparación controlada de velocidad entre v1 y v2.

El notebook v2 de palabras utiliza la misma caché de kernels por partición que
los demás. Esta reutilización no cambia el modelo: en una sola vista el peso
es 1 y se mantiene el ajuste de vocabulario, IDF y alpha dentro de los folds.

## RoBERTa aislado, fusión tardía y control de información

Los experimentos 08–12 conservan las cinco particiones externas, las etiquetas,
las máscaras, el grid de alpha, las semillas y las cuatro tablas comunes.
08 conserva la representación RoBERTa previa y cambia únicamente el uso de esa
representación como predictor aislado. 09 combina las predicciones de 04 y 08;
sus predicciones base externas deben coincidir con las de los modelos aislados.

La fusión tiene **tres niveles**. Cada fold externo reserva sus etiquetas.
Dentro de su entrenamiento, tres folds meta generan predicciones OOF de las
dos bases. En cada entrenamiento meta, otros tres folds eligen sus alphas,
aprendiendo vocabulario/IDF solo con los autores de cada entrenamiento.
Así, ni siquiera la selección de alpha usa la etiqueta del autor predicho
en meta OOF. Un peso de RoBERTa por rasgo se ajusta por mínimos cuadrados,
limitado a [0,1], sobre esas predicciones meta OOF. No hay intercepto adicional
ni pesos elegidos con la evaluación externa. Test utiliza pesos recalibrados
con todo train mediante el mismo procedimiento.

Los pesos no son importancias psicológicas. Se guardan `pesos_por_fold.csv`,
`pesos_finales.csv`, alphas de las bases y `calibracion_oof.csv`, con el autor,
su fold meta y las predicciones base para auditar el ajuste. Los tests modifican
las etiquetas reservadas y verifican que no cambian pesos ni predicciones;
también comprueban que una etiqueta meta reservada no modifica su propia
predicción base ni su selección de alpha.

Para el control, `features/matched_blocks.py` reconstruye los bloques RoBERTa
ya seleccionados, con decodificación UTF-8 estricta. Se mantienen **57.831 de
58.259 bloques**: 427 contienen fragmentos UTF-8 partidos y uno queda vacío.
Se excluyen de ambas vistas y se auditan en `matched_64x512/blocks.csv`.
Las fronteras de tokens especiales se convierten en saltos de línea para
TF-IDF, omitiendo los saltos exteriores. No se introducen caracteres de
reemplazo, IDs ni nombres en las características. La selección no usa etiquetas.
El encoder conserva sus token IDs originales; sus vectores se agregan con
exactamente la misma máscara de bloques que el corpus léxico compartido.

Comparaciones previstas: 04 frente a 10 cambia la información disponible para
TF-IDF; 08 frente a 11 cambia únicamente los bloques excluidos por el control;
10 frente a 11 compara representaciones con la misma muestra; 04 frente a 09
y 10 frente a 12 miden el aporte de la fusión tardía. No se cambia el pooling,
el encoder ni la regularización para atribuir estas diferencias a otra causa.

Preparación, después de tener v2 y el modelo local:

```sh
uv run python -m features.roberta --offline --posts data/processed_v2/posts_clean.csv --blocks-dir data/features_v2/roberta_blocks_64x512 --output-dir data/features_v2/roberta_frozen_blocks --batch-size 64
uv run python -m features.matched_blocks --embeddings-dir data/features_v2/roberta_frozen_blocks
uv run python -m features.tfidf --posts data/features_v2/matched_64x512/posts_blocks.csv --output-dir data/features_v2/matched_64x512/tfidf_full
```

La representación RoBERTa compartida se deriva mediante
`features.matched_blocks.prepare_embeddings`, con origen
`data/features_v2/roberta_frozen_blocks`, máscara
`data/features_v2/matched_64x512/keep_mask.npy` y salida
`data/features_v2/matched_64x512/roberta_frozen`. Esta operación no usa GPU.
Los directorios existentes se validan; los TF-IDF no se sobrescriben.

```sh
uv run python -m baselines.create_followup_notebooks
uv run python baselines/execute_notebooks.py notebooks/v2/08_roberta_ridge.ipynb notebooks/v2/09_late_fusion_tfidf_roberta.ipynb notebooks/v2/10_tfidf_words_chars_matched_ridge.ipynb notebooks/v2/11_roberta_matched_ridge.ipynb notebooks/v2/12_late_fusion_matched.ipynb
uv run python -m baselines.export_metrics --include-followup
```

El exportador amplía las métricas y el ZIP a los doce modelos. Los experimentos
nuevos no tienen equivalente v1: esas celdas de comparación quedan vacías.

## Curva de 8, 16, 32 y 64 bloques

El notebook 13 varía únicamente el límite de bloques por autor. Reconstruye
la prioridad BLAKE2b original a partir de semilla, autor y número de bloque
candidato. Los subconjuntos son anidados y equivalen a muestrear directamente
K bloques de todo el historial; no se toman los primeros K en orden de CSV.
Cada autor conserva `min(K, disponibles)` bloques. Se usan los bloques
originales de 08, sin la máscara UTF-8 del control compartido de 10–12.

Se mantienen encoder, media uniforme, L2 por autor, cinco folds externos,
tres internos y búsqueda de alpha. No hay inferencia nueva del encoder.
La representación de 64 bloques debe coincidir bit a bit con 08 y reutiliza
sus métricas y predicciones. Los otros tres presupuestos tienen modelos,
predicciones y las cuatro tablas comunes en `data/baselines_v2/roberta_blocks_08_ridge`,
`roberta_blocks_16_ridge` y `roberta_blocks_32_ridge`.

`data/features_v2/roberta_block_budgets/` conserva máscaras, vectores y
`block_selection.csv`, con rangos de prioridad e inclusión en cada presupuesto.
`data/baselines_v2/roberta_blocks_curve/` reúne resumen, rasgos, folds,
cobertura efectiva, diagnósticos en grupos fijos según disponibilidad de
bloques y figuras PNG, SVG y PDF. El ZIP propio incluye la auditoría de selección.
El tiempo de los ajustes depende de la caché y no mide coste de inferencia.

```sh
uv run python -m baselines.create_block_curve_notebook
uv run python baselines/execute_notebooks.py notebooks/v2/13_roberta_block_budget_curve.ipynb
uv run python -m baselines.export_metrics --include-followup --include-curve
```

El generador rechaza sobrescribir el notebook. Al repetir su ejecución se
validan y reutilizan los puntos ya guardados. La curva está prefijada: no se
selecciona K con sus folds externos ni se presenta el mínimo como una
evaluación independiente de esa selección. Elegir K para un modelo posterior
requeriría incluirlo en su validación interna. Presupuestos superiores a 64
requieren ampliar la muestra de embeddings y no se extrapolan desde esta caché.

## MIL: media uniforme frente a atención lineal por rasgo

Los notebooks 14 y 15 usan los 64 bloques originales, sin la máscara UTF-8 del
control léxico, y mantienen los mismos folds externos. Solo difiere si las
cinco consultas lineales `q_r @ h_b` se aprenden o permanecen fijas en cero.
Ambos parten de pesos de atención uniformes. La agregación es media ponderada,
normalización L2 por autor y cabeza afín independiente por rasgo. No hay MLP,
proyecciones aprendidas de valores, dropout, fine-tuning ni nueva inferencia
del encoder. Los bloques conservan sus magnitudes originales.

Para cada alpha candidato, las cabezas se inicializan en el óptimo Ridge
calculado exclusivamente con autores de entrenamiento y las características
uniformes. Ambos modelos usan Adam full-batch con learning rate 0,003, epsilon
1e-7, float32, TF32 desactivado y algoritmos deterministas. Esta inicialización
evita un control débil por entrenar la cabeza desde cero. El control entrena
3.845 parámetros y la atención 7.685; ninguno entrena parámetros del encoder.

La salida se parametriza como `mu + 100 * (w @ z + b)`. La escala 100 es fija.
Se optimiza por rasgo `MSE/100² + alpha/n_observados * ||w||² + lambda * ||q||²`,
sin penalizar el bias. El grid de alpha es el mismo de Ridge; atención añade
L2 de consultas 0,1 / 0,01 / 0,001, con desempates exactos a favor de la mayor.
NaN se ignora por rasgo y cero es válido. En entrenamiento los autores vacíos
participan como vectores cero en la cabeza, como en Ridge; en evaluación se
les asigna la media observada del entrenamiento correspondiente.

Dentro de cada entrenamiento externo, tres folds internos eligen regularización
y épocas por rasgo. Cada ajuste contempla epoch=0, paciencia 20, máximo 200 y
mejora mínima de 0,001 RMSE. Se concatenan las predicciones internas para elegir
la configuración. El refit usa todo el entrenamiento externo durante la mediana
de las tres mejores épocas internas, sin consultar sus etiquetas externas.
Para test se repite el procedimiento dentro de todo train. Las configuraciones
se entrenan vectorizadas pero tienen parámetros y gradientes independientes;
se comprueba su equivalencia con ajustes separados en tests.

`data/features_v2/mil_64/` conserva la correspondencia autor/slot/bloque y las
características uniformes. `data/baselines_v2/mil_mean_linear/` y
`mil_trait_attention_linear/` contienen las cuatro tablas comunes, búsquedas,
selecciones por fold, curvas internas, refits, diagnóstico train/validación,
modelos finales y por fold. `attention_oof.npy` y `attention_test.npy` guardan
autor × slot × rasgo; padding y bolsas vacías tienen peso cero. Las posiciones
se identifican con `mil_64/bag_block_indices.npy`. Estos pesos describen el
comportamiento del modelo y no prueban relevancia psicológica ni causalidad.

`data/baselines_v2/mil_comparison/` compara ambas variantes con Ridge y TF-IDF,
incluye deltas por rasgo y figuras PNG/SVG/PDF. Su ZIP incluye modelos,
predicciones, mapas de atención y correspondencias con bloques. La referencia
TF-IDF conserva todo su historial; la comparación controlada es 14 frente a 15.

```sh
uv run python -m baselines.create_mil_notebooks
uv run python baselines/execute_notebooks.py notebooks/v2/14_mil_mean_linear.ipynb notebooks/v2/15_mil_trait_attention_linear.ipynb
uv run python -m baselines.export_metrics --include-followup --include-curve --include-mil
```

El generador rechaza sobrescribir notebooks. Los ajustes internos se cachean
por fuentes, autores, etiquetas internas, parámetros y código; al repetir se
validan las firmas antes de reutilizar resultados. La prueba de separación
modifica las etiquetas externas y verifica que selección, parada y predicciones
no cambian. Las métricas se amplían a los diecisiete modelos sin modificar los
resultados anteriores.

## Información, dispersión y contexto: notebooks 16–20

16 reutiliza los vectores originales sin inferencia del encoder: concatena media
y desviación típica poblacional (`ddof=0`) y normaliza L2 conjuntamente. Su
comparación controlada es 08. Para autores con un bloque la desviación es cero;
sin texto se mantiene el prior y no se excluye al autor.

17–19 seleccionan hasta **64 posts completos** por autor mediante hash de semilla,
autor e ID original. Este presupuesto difiere de los 64 **bloques** de 08.
Las dos extracciones conservan los mismos 86.946 posts y 4.949.398 tokens de
contenido entre train y test, con identidad y orden comprobados por post.
Los posts largos se dividen sin truncar su final. El encoder mantiene revisión,
precisión y pooling de tokens; las características no usan etiquetas.

17 codifica posts independientes y combina los fragmentos de cada post por
número de tokens antes de promediar posts por autor. 18 empaqueta el mismo
contenido en ventanas arbitrarias de 512 tokens, recupera cada post mediante
sus segmentos y conserva exactamente la misma ponderación por post. **17 frente
a 18 controla el efecto del contexto**. 19 reutiliza la inferencia de 18 y cambia
solo a media por bloque. Todas las medias por autor terminan con L2.

`data/features_v2/post_context_control/` conserva selección, tokens, segmentos,
vectores individuales de contextos y posts sin normalizar, checkpoints y hashes.
Así se puede cambiar el pooling sin repetir RoBERTa. Los vectores originales de
los 64 bloques siguen en `data/features_v2/roberta_frozen_blocks/`.

20 reúne RMSE, Pearson y Spearman de residuos externos `y - predicción`, sesgos,
correlación de predicciones y R². Compara TF-IDF completo y texto compartido,
separa autores con texto y guarda también resultados por fold. Estas correlaciones
no intervienen en el ajuste de los pesos de fusión. Los estratos de disponibilidad
usan bloques candidatos antes del muestreo; contienen autores distintos y son
descriptivos. La curva de presupuestos del notebook 13 conserva la población.

```sh
uv run --locked --offline python -m features.post_context --device cuda
uv run --locked --offline python -m baselines.create_representation_notebooks
uv run --locked --offline python baselines/execute_notebooks.py notebooks/v2/16_roberta_mean_std_ridge.ipynb notebooks/v2/17_roberta_individual_posts_ridge.ipynb notebooks/v2/18_roberta_packed_posts_ridge.ipynb notebooks/v2/19_roberta_packed_blocks_ridge.ipynb notebooks/v2/20_representation_diagnostics.ipynb
uv run --locked --offline python -m baselines.export_metrics --include-followup --include-curve --include-mil --include-representations
```

El generador se utiliza solo si todavía no existen los notebooks. La extracción
se reanuda y valida las fuentes; los resultados compatibles se reutilizan.
La serie completa exporta 21 modelos. Tablas, figuras y ZIP del diagnóstico:
`data/baselines_v2/representation_diagnostics/`. El resumen común de todos los
modelos permanece en `data/baselines_v2/metricas_tabla_completa.csv`.

Los resultados observados no mejoran la media de RoBERTa: media 29,815 frente
a media + desviación 29,877. Sobre los mismos posts, separados obtiene 29,876;
empaquetados con media por post 29,827; con media por bloque 29,854. Son diferencias
OOF descriptivas, sin una prueba de significación. No se añade atención más compleja.

## Ablación léxica y de escritura: notebooks 21–31

21–23 evalúan 19 estadísticas de escritura, 66 columnas léxicas y 85 completas
con Ridge. 24 y 25 comparan las mismas 85 con CatBoost y SVR-RBF. 26–28 añaden
cada grupo al TF-IDF de palabras + caracteres. El extractor original permanece
intacto; la [auditoría de características](../features/README.md) documenta
frecuencias, truncado, autores vacíos, patrones discutibles y preprocesado.

29 añade controles para interpretar los grupos: dos variables de volumen,
17 estadísticas sin ellas y 57 columnas léxicas sin las nueve de MBTI. La
eliminación de columnas MBTI no elimina todas las señales correlacionadas de
autoinforme. También evalúa una variante que adapta tres contadores a los
marcadores de preprocesado, manteniendo el baseline original independiente.

Ridge y SVR usan StandardScaler aprendido solo con autores de cada entrenamiento.
CatBoost usa los valores originales. Las máscaras de etiquetas se aplican por
rasgo y los autores sin texto reciben siempre el prior de su entrenamiento.
Ridge conserva el grid anterior. SVR fija epsilon=1 y busca C=1/10/100/1000 y
gamma=(0,1/1/10)/dimensiones no constantes. CatBoost fija 300 árboles, learning
rate 0,05, CPU y semillas, y busca profundidad 2/4 y L2=3/30; no usa validación
externa para parada temprana. Los parámetros siguen la
[documentación de CatBoost](https://catboost.ai/docs/en/references/training-parameters/common).

Para concatenar, se divide el bloque denso estandarizado por la raíz de sus
dimensiones no constantes en entrenamiento. Así su energía media por autor es
comparable a la de TF-IDF, que ya tiene L2 por vista. Se concatenan bloques
escalados por `sqrt(1-lambda)` y `sqrt(lambda)`, sin otro L2. Lambda se elige entre
0/0,01/0,1/0,5/0,9 conjuntamente con alpha, por rasgo y dentro de tres folds.
El vocabulario y el IDF se siguen reajustando en cada entrenamiento. Lambda=0
incluye el TF-IDF de referencia y sirve como control de equivalencia.

30 selecciona una de las cinco familias aisladas por RMSE medio interno, con
parámetros por rasgo. La familia puede cambiar entre folds; no se escoge usando
el ranking externo. Se evalúa ese selector como un modelo adicional y se combina
con TF-IDF mediante pesos convexos por rasgo. Cada fold externo ajusta los pesos
con OOF meta; cada entrenamiento meta contiene su propia CV de tres folds para
escalado, parámetros y familia. Es el mismo esquema estricto de tres niveles
de la fusión anterior. Para test se repite dentro de todo train.

31 reúne RMSE global, medio y por rasgo, contrastes entre grupos, correlaciones
de predicciones y residuos OOF respecto a TF-IDF, escalas seleccionadas, pesos
de fusión y figuras. También guarda perfiles y redundancias descriptivas de
columnas, sin interpretar los pesos como causas psicológicas. Los resultados
están en `data/baselines_v2/estilo_ablation/`, incluido `ablacion_estilo.zip`.

```sh
uv sync --locked
uv run --locked --offline python -m features.estilo_dataset
uv run --locked --offline python -m baselines.create_estilo_notebooks
uv run --locked --offline python baselines/execute_notebooks.py notebooks/v2/2[1-9]_*.ipynb notebooks/v2/3[01]_*.ipynb
uv run --locked --offline python -m baselines.export_metrics --include-followup --include-curve --include-mil --include-representations --include-estilo
```

El generador se utiliza solo si todavía no existen los notebooks. Las búsquedas
compatibles se reutilizan con claves que incluyen código, fuentes, versiones,
autores y únicamente las etiquetas de entrenamiento. La serie añade 14 modelos
y controles: el exportador completo reúne 35, sin alterar los 21 anteriores.

En la ejecución v2, las 85 originales con CatBoost dan RMSE medio 29,302 y
global 29,330. La selección interna elige CatBoost en todos los folds externos;
la fusión obtiene medio 28,991 y global 29,024, frente a TF-IDF 29,148 / 29,183.
Las tres concatenaciones lineales no mejoran el RMSE medio de TF-IDF.
Son resultados descriptivos del corpus v2: se han revisado 11 publicaciones
de 9 autores train con referencias explícitas a resultados de personalidad
que el filtro actual no elimina. No se ha comprobado si coinciden con las
etiquetas objetivo, ni se han utilizado para reconstruirlas. Antes de afirmar
que una mejora es robusta a revelaciones se requiere repetir con exclusión
común en todas las representaciones. La auditoría y las limitaciones viajan
con las tablas y el ZIP del estudio.

## V3: corpus corregido, ablaciones CatBoost y SHAP

Los ocho notebooks de `notebooks/v3/` separan reproducción, fusión, ablaciones
CatBoost, correcciones, complementariedad, estabilidad pareada, SHAP y resumen.
El filtro común añade exclusiones explícitas Big Five; mantiene MBTI/eneagrama
y el resto del preprocesado v2. Los [detalles de las representaciones](../features/README.md)
documentan qué cambia y qué se conserva.

Se mantienen autores, etiquetas/máscaras, cinco folds externos, tres internos,
semillas y grids. Las cinco familias originales se seleccionan internamente
como en v2. Las fusiones adicionales fijan los grupos de antemano y anidan
parámetros y pesos. Una fusión fija de 85 CatBoost sirve de control para atribuir
las diferencias al grupo y no a la selección de familia. Los resultados externos
y SHAP no se usan para elegir columnas, variantes ni parámetros.

El motor numérico v2 permanece congelado. `baselines/estilo_v3.py` conserva su
protocolo y añade rutas v3, modelos externos con checkpoints y SHAP de validación.
`estilo_v3_suite.py` organiza los 32 modelos y controles, incluida la fusión fija
de 85. Los caches se distinguen por corpus, características, código, versiones,
índices y etiquetas del entrenamiento correspondiente.

La estabilidad se calcula con errores emparejados de cada autor/rasgo, diferencias
por fold y una evaluación excluyendo cada fold del score. El bootstrap usa 5.000
remuestreos de autores, con sus cinco rasgos juntos y estratificación por fold.
Es una incertidumbre condicional a los predictores OOF ajustados: no incluye
variación de reentrenar/seleccionar modelos. Los folds comparten entrenamiento
y no se tratan como cinco réplicas independientes.

Tree SHAP se calcula con la [implementación nativa de CatBoost](https://catboost.ai/docs/en/concepts/shap-values),
usando los modelos externos y solo texto/características de validación, sin sus
etiquetas. Se verifica aditividad y se guarda el ajuste por clipping por separado.
Los autores vacíos tienen contribuciones cero y el prior como valor base.
Se exportan importancias por rasgo/fold, contribuciones por familias y figuras
de dependencia para responsabilidad. Las asociaciones de familias con residuos
TF-IDF son descriptivas; las pruebas de complementariedad son las fusiones por
grupos predefinidos. Las atribuciones de columnas correlacionadas pueden repartirse
o compensarse y no demuestran causalidad psicológica.

```sh
uv run --locked --offline python -m baselines.prepare_estilo_v3
uv run --locked --offline python -m baselines.create_estilo_v3_notebooks
uv run --locked --offline python -m baselines.estilo_v3_suite --phase all --jobs 6
uv run --locked --offline python baselines/execute_notebooks.py notebooks/v3/*.ipynb
```

El generador se utiliza solo si todavía no existen los notebooks. Las búsquedas
y los modelos compatibles se reutilizan. Cada modelo conserva las cuatro tablas
comunes en `data/baselines_v3/<modelo>/`. El estudio completo y su ZIP están en
`data/baselines_v3/estilo_ablation/`, con comparación v2/v3, diferencias pareadas,
correlaciones, pesos y SHAP. Los 35 modelos v2 y sus notebooks se preservan.

La ejecución v3 obtiene RMSE medio/global 29,149/29,184 para TF-IDF y
28,976/29,008 para la fusión original reproducida. La diferencia media es
−0,173, con IC95 bootstrap pareado condicional [−0,255; −0,088]; mejora en los
cinco folds y al excluir cualquiera del score. Las 66 léxicas + CatBoost dan
29,354 y su fusión 28,991; las 19 de escritura dan 30,366 y su fusión 29,159.
Sin las nueve columnas MBTI, las 76 restantes dan 29,840 y su fusión 29,145.
Esto sitúa gran parte de la señal complementaria en el bloque léxico, con
una aportación importante de sus categorías MBTI. Para responsabilidad, `J/P`,
trabajo y salud mental aparecen entre las atribuciones de validación principales.
Las correcciones por separado no garantizan una mejora y su combinación no
supera la fusión original en esta ejecución. Las comparaciones siguen siendo
descriptivas y SHAP no identifica efectos causales.

La revisión de las 25 exclusiones está registrada en
`preprocessing/bigfive_results_review.json`. La preparación comprueba que las
fuentes y las exclusiones coinciden con esa revisión antes de restaurar sus
metadatos. Los ensayos iniciales del filtro y del control fijo se conservan
en `data/audits/` y no se usan como resultados del estudio.

## Ejecutar

Selecciona el intérprete `.venv/bin/python` al abrirlos en tu editor. Para
ejecutarlos por lotes desde la raíz y guardar las salidas:

```sh
uv run python baselines/execute_notebooks.py
```

Para ejecutar solo uno:

```sh
uv run python baselines/execute_notebooks.py notebooks/01_baseline_media.ipynb
```

La ejecución por lotes fuerza el Python del entorno activo y guarda los archivos
temporales de Jupyter dentro de `.jupyter/`. Los notebooks léxicos pueden tardar
varios minutos: primero cachean conteos sin filtrar y luego reajustan vocabulario,
IDF y regresores dentro de todas las particiones. La selección de vocabulario
del cache ha sido contrastada numéricamente con `TfidfVectorizer` directo.
No se usan las matrices TF-IDF finales para evaluar folds.

Para ejecutar solo los nuevos experimentos:

```sh
uv run python baselines/execute_notebooks.py notebooks/03_baseline_tfidf_chars_ridge.ipynb notebooks/04_baseline_tfidf_words_chars_ridge.ipynb
```

Los bloques léxicos usan **el corpus limpio completo**, sin limitar a 2.000 posts. Se mantienen
hasta 200.000 características por bloque. En el combinado se concatena
`sqrt(0.5) * X_words` con `sqrt(0.5) * X_chars`, sin una segunda normalización;
no se promedian las predicciones de los modelos individuales ni se eligen
pesos con la validación externa. Durante validación, la identidad
`K = 0.5 * K_words + 0.5 * K_chars` evita materializar 400.000 columnas.

La caché de Gram en `data/features/tfidf_gram_cache/` incluye en su clave los
índices de ambas particiones, las fuentes, los parámetros y las versiones.
Sus matrices no dependen de las etiquetas y se pueden reutilizar para otros
alphas o combinaciones fijas. Los regresores se vuelven a entrenar.

## Serie RoBERTa

La [extracción compartida](../features/ROBERTA.md) utiliza el modelo general
congelado y una revisión fija. Tokeniza todo el historial para seleccionar hasta
64 bloques de 512 tokens por autor, hace mean pooling sin padding/especiales,
promedia bloques y normaliza L2 por autor. Los tres notebooks reutilizan las
mismas matrices de 768 dimensiones, con checkpoints para reanudar la extracción.

Se fija un 50 % para RoBERTa y otro 50 % para la representación léxica. En el
notebook 07, ese 50 % léxico se divide a partes iguales: pesos 0,5 para RoBERTa,
0,25 para palabras y 0,25 para caracteres. La combinación concatena bloques
escalados por la raíz de su peso. Mantiene el peso de RoBERTa al comparar 05 y
07; los pesos no se eligen con resultados de los folds externos.

```sh
uv run python -m features.roberta --batch-size 64
uv run python baselines/execute_notebooks.py notebooks/05_roberta_words_ridge.ipynb notebooks/06_roberta_chars_ridge.ipynb notebooks/07_roberta_words_chars_ridge.ipynb
```

Si falta la extracción, el primer notebook la inicia en CUDA. Los demás la
reutilizan. Los embeddings congelados pueden precomputarse fuera de los folds;
los TF-IDF y todos los ajustes supervisados mantienen la separación de folds.

## Resultados

Cada modelo tiene su directorio en `data/baselines/`: `media`,
`tfidf_words_ridge`, `tfidf_chars_ridge` y `tfidf_words_chars_ridge`.
La serie neuronal utiliza `roberta_words_ridge`, `roberta_chars_ridge` y
`roberta_words_chars_ridge`, con el mismo formato de archivos y tablas.

| Archivo | Contenido |
|---|---|
| `resumen.csv` | Score OOF principal, métrica global secundaria, cobertura y tiempo |
| `por_rasgo.csv` | Cinco RMSE y su media |
| `por_fold.csv` | Diagnósticos por partición externa |
| `por_cobertura.csv` | Toda la población, con texto y sin texto |
| `pred_oof.csv`, `pred_oof.npy` | Predicciones externas de todos los autores de train |
| `pred_test.csv`, `pred_test.npy` | Predicciones finales de los 323 autores de test |
| `modelo.joblib` | Modelo ajustado con todo train |
| `metadata.json` | Protocolo, parámetros, versiones y hashes de fuentes |

Los baselines de Ridge añaden las búsquedas de alpha y las elecciones por fold
y para el ajuste final. `comparacion_baselines.csv` conserva la comparación
inicial de media y palabras; `comparacion_individuales.csv` añade caracteres y
`comparacion_todos_baselines.csv` incluye los cuatro modelos, por rasgo y MEDIA.
`comparacion_roberta.csv` reúne los siete y la diferencia entre RoBERTa + palabras
y la variante triple, que responde a la aportación condicional de caracteres.
Los resultados se actualizan al recalcular
los notebooks; los originales, el preprocesado y los TF-IDF finales se conservan.

El score principal concatena OOF y calcula el RMSE por rasgo una sola vez antes
de promediar. Los scores de folds y el subgrupo con texto son diagnósticos.
Los resultados son exploratorios de este protocolo; no son puntuaciones de test
ni reproducciones exactas del baseline hashing del informe.

## Comprobaciones

```sh
uv run python -m unittest discover -s baselines/tests -v
```
