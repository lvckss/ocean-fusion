# TECLIN - BIG FIVE (P5)

Proyecto de predicción de personalidad Big Five a partir de publicaciones de
Reddit. El entorno de trabajo está gestionado por `uv`, con Python 3.12.
El preprocesado actual utiliza únicamente la biblioteca estándar.

## Entorno

Desde la carpeta del proyecto:

```sh
uv sync --locked
source .venv/bin/activate
```

El entorno está en `.venv/` y su nombre visible es `TECLIN - BIG FIVE (P5)`.
También se puede trabajar sin activarlo usando `uv run`.

Para recrear el entorno con ese mismo nombre visible, si se ha eliminado:

```sh
uv venv --python 3.12 --prompt 'TECLIN - BIG FIVE (P5)'
uv sync --locked
```

`pyproject.toml` declara el proyecto, `.python-version` selecciona Python 3.12 y
`uv.lock` fija la resolución de dependencias. La caché de `uv` queda dentro de
`.uv-cache/`. Para añadir una dependencia futura se utiliza `uv add paquete`.

## Preprocesado

El preprocesado actual (v2) permite menciones de inventarios y tests genéricos
de personalidad. Su salida por defecto es `data/processed_v2/`:

```sh
uv run python preprocessing/preprocess.py --max-posts 2000
```

Las reglas y los archivos generados se explican en
[preprocessing/README.md](preprocessing/README.md).

`data/processed/` conserva v1. Las representaciones, modelos y resultados ya
guardados de los notebooks 01–07 utilizan esa versión; no se modifican al
generar v2. Los experimentos con v2 están en `notebooks/v2/`, con representaciones
en `data/features_v2/` y resultados en `data/baselines_v2/`. La ejecución y la
exportación de métricas se explican en [notebooks/README.md](notebooks/README.md).

La serie v2 08–12 añade RoBERTa aislado, fusión tardía por rasgo con validación
de tres niveles y controles con los mismos bloques de texto. Los embeddings
individuales se conservan en `data/features_v2/roberta_frozen_blocks/` para
futuros experimentos de pooling y MIL sin repetir la inferencia del encoder.

El notebook v2 13 evalúa 8, 16, 32 y 64 bloques por autor con subconjuntos
anidados, el mismo pooling y Ridge. Sus tablas y figuras están en
`data/baselines_v2/roberta_blocks_curve/`. La curva utiliza Matplotlib,
incluido en el entorno uv, y guarda PNG, SVG y PDF.

Los notebooks v2 14 y 15 comparan media uniforme y atención lineal por rasgo
sobre los mismos 64 bloques, con RoBERTa congelado, las mismas cabezas y
regularización/parada temprana internas. Resultados y figuras:
`data/baselines_v2/mil_comparison/`.

Los notebooks v2 16–20 estudian media + desviación típica y publicaciones
independientes frente a ventanas de 512 tokens sobre idéntico contenido.
Conservan representaciones individuales para cambiar el pooling sin repetir
el encoder. El diagnóstico reúne RMSE por rasgo, correlaciones de residuos OOF,
curva de presupuestos y disponibilidad natural de bloques. Tablas, figuras y ZIP:
`data/baselines_v2/representation_diagnostics/`. El [protocolo y los comandos](notebooks/README.md)
explican los controles y la diferencia entre limitar posts y limitar bloques.

Los notebooks v2 21–31 evalúan las características del compañero: 66 léxicas,
19 de escritura y sus 85 combinadas, con Ridge, CatBoost, SVR-RBF, concatenaciones
con TF-IDF y fusión tardía con selección interna de familia. Incluyen auditoría
del extractor original, controles de volumen/MBTI/marcadores, correlaciones OOF
y pesos aprendidos. Tablas y figuras: `data/baselines_v2/estilo_ablation/`.

La serie [v3](notebooks/v3/) aplica un filtro común adicional de resultados
explícitos Big Five y conserva las conversaciones/autoinformes MBTI y eneagrama.
Reproduce los baselines y la fusión, añade las ablaciones CatBoost, controles
de correcciones, estabilidad pareada por autor/fold y Tree SHAP de validación.
El extractor original y los experimentos v2 se preservan. Preparación y ejecución:

```sh
uv run --locked --offline python -m baselines.prepare_estilo_v3
uv run --locked --offline python -m baselines.estilo_v3_suite --phase all --jobs 6
uv run --locked --offline python baselines/execute_notebooks.py notebooks/v3/*.ipynb
```

Datos y representaciones: `data/processed_v3/`, `data/features_v3/`.
Resultados, figuras y auditorías: `data/baselines_v3/estilo_ablation/`.
La ejecución v3 da RMSE medio 29,149 para TF-IDF y 28,976 para la fusión,
con una mejora observada en los cinco folds. El [resumen ejecutado](notebooks/v3/08_resumen_estudio.ipynb)
incluye ablaciones, intervalos pareados y SHAP por rasgo.

## TF-IDF de palabras y caracteres

```sh
uv run python features/tfidf.py
```

Genera las dos representaciones por autor sobre el corpus limpio completo,
con vocabulario e IDF ajustados exclusivamente en train. Parámetros, archivos
y uso correcto en validación: [features/README.md](features/README.md).

TF-IDF utiliza NumPy, SciPy, scikit-learn y joblib, gestionados por `uv`.
Las dependencias se descargan de PyPI con `uv sync --locked`; las versiones
exactas y los hashes de las distribuciones quedan registrados en `uv.lock`.

## Pruebas

```sh
uv run python -m unittest discover -s preprocessing/tests -v
uv run python -m unittest discover -s features/tests -v
uv run python -m unittest discover -s baselines/tests -v
```

El [visor local](visor/README.md) puede arrancarse con:

```sh
uv run python visor/server.py
```

## Notebooks de baselines

Los siete [notebooks](notebooks/README.md) (cuatro baselines de referencia y tres
mezclas con RoBERTa congelado) comparten notación, folds y tablas de resultados.
Para ejecutarlos con el entorno del proyecto y guardar sus salidas:

```sh
uv run python baselines/execute_notebooks.py
```

La [extracción de RoBERTa](features/ROBERTA.md) se comparte entre los notebooks
05–07 y está preparada para la RTX 3080, con caché y reanudación por autor:

```sh
uv run python -m features.roberta --batch-size 64
```
