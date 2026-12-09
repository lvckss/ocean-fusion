# Datos y artefactos locales

El repositorio contiene el código, los notebooks y la documentación del proyecto.
Los archivos de datos y los artefactos generados se conservan fuera de Git.

Para trabajar con el corpus, coloca los archivos originales en estas rutas:

- `data/authors_train.csv`: autores y etiquetas de entrenamiento.
- `data/authors_test.csv`: autores de prueba.
- `data/posts_v2.csv`: publicaciones originales.

Estos archivos se obtienen del material original de la práctica. El archivo
local `docs/material.zip` también está excluido del repositorio.

El corpus de referencia actual es `data/processed_v3/posts_clean.csv`.
Las versiones anteriores se encuentran en `data/processed/` y
`data/processed_v2/`. El código de preprocesado y revisión está en
[experiments/scripts/preprocessing](../experiments/scripts/preprocessing/).

Las características se almacenan en `data/features*/`, los modelos descargados
en `data/models/` y los resultados de experimentos en `experiments/results/`.
`data/baselines*` son enlaces locales a las carpetas de resultados.

Para ejecutar `python -m experiments.scripts.predict_current --check` hacen
falta el modelo y las predicciones de
`experiments/results/v3/late_fusion_tfidf_estilo/`, las matrices TF-IDF de
`data/features_v3/tfidf_full/` y las características manuales de
`data/features_v3/estilo/`. Las pruebas de integración también utilizan datos
y resultados locales; una clonación del repositorio no incluye esos artefactos.
