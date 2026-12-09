# RoBERTa congelado: extracción compartida por autor

Modelo general [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base),
revisión fija `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. No se usan checkpoints
de personalidad ni se adapta el encoder a nuestras etiquetas. Se cargan pesos
Safetensors locales, sin código remoto, con dropout y gradientes desactivados.

## Ejecutar en la RTX 3080

Desde la raíz del proyecto y con el entorno de uv:

```sh
uv sync --locked
uv run python -m features.roberta --benchmark --batch-size 16
uv run python -m features.roberta --batch-size 64
```

Estos valores por defecto conservan los experimentos v1. Para el corpus v2 se
reutilizan los pesos generales y se recalculan bloques y embeddings en otras
salidas:

```sh
uv run python -m features.roberta --offline --posts data/processed_v2/posts_clean.csv --blocks-dir data/features_v2/roberta_blocks_64x512 --output-dir data/features_v2/roberta_frozen --batch-size 64
```

`--posts` forma parte de los hashes de entrada; una caché preparada con otro
corpus se rechaza. Los notebooks `notebooks/v2/` usan esta nueva extracción.

El benchmark utiliza el modelo real con bloques de 512 tokens e informa de
bloques/segundo y pico de VRAM. La extracción usa CUDA/FP16, con pooling y
acumulación en mayor precisión. Si falta VRAM se reduce el batch; CUDA ausente
produce un error explícito. `--device cpu` está disponible para pruebas
deliberadas, sin activar silenciosamente una extracción completa en CPU.

En esta RTX 3080 se midieron unos 479 bloques/s con batch 16 y 512 bloques/s
con batch 64. Se eligió batch 64 para la extracción, con un pico de memoria
de PyTorch de 0,76 GiB en el benchmark. Son medidas de inferencia del modelo,
no tiempos de tokenización ni puntuaciones de personalidad.

Los pesos y tokenizador se guardan en `data/models/roberta-base/`, con su
revisión y hashes. Una vez descargados se puede utilizar `--offline`.
No se envían textos a una API de inferencia.

## Selección y representación

1. Recorrer todos los posts de `posts_clean.csv` y tokenizarlos sin truncar.
2. Empaquetar posts cortos por autor, con separadores EOS, y dividir los largos.
   Cada bloque tiene hasta 512 tokens, incluidos BOS/EOS. Se conservan los
   finales de los posts en el conjunto de bloques candidatos.
3. Seleccionar hasta 64 bloques por autor con prioridades pseudoaleatorias
   BLAKE2b, semilla `20261125`. Se muestrea sobre todo el historial disponible;
   el orden del CSV no se interpreta como una cronología. Las etiquetas no
   intervienen en el muestreo.
4. Extraer la última capa oculta y promediar sus tokens, excluyendo especiales
   y padding. Se promedian uniformemente los bloques seleccionados por autor.
5. Normalizar L2 el vector resultante de 768 dimensiones. Sin bloques válidos,
   conservar el autor con vector cero.

La media por bloque es la decisión inicial del experimento; no se afirma que
sea un pooling óptimo. La selección es reproducible con la configuración fijada.
Las versiones, precisión y GPU se registran para documentar el cálculo numérico.

## Cachés y reanudación

Las extracciones nuevas guardan también **cada embedding de bloque**, antes de
normalizar o agregar por autor. La extracción v2 ampliada está en
`data/features_v2/roberta_frozen_blocks/`: `E_blocks.npy` es float32,
58.259 × 768, y se alinea con `author_rows.npy`, `block_numbers.npy` y
`lengths.npy`. Se conservan magnitudes originales; no se aplica L2 por bloque.
`block_checkpoints/` permite reanudar por autor junto con `checkpoints/`.
El manifiesto incluye los hashes, forma, dtype y método de pooling.

`aggregate_blocks` reproduce media uniforme + L2, admite máscaras de selección
y no requiere ejecutar el encoder. En la extracción v2 se comprobó que la
reagregación coincide bit a bit con los vectores de autor anteriores.
Estos archivos permiten futuros poolings y atención sobre bloques congelados.
Los token IDs de los bloques siguen disponibles en el directorio de selección.

El formato nuevo es versión 2. Un directorio antiguo sin vectores individuales
se rechaza al pedir otra extracción: hay que elegir una salida nueva, como
`roberta_frozen_blocks`, para conservar los experimentos anteriores.

- `data/features/roberta_blocks_64x512/`: bloques de token IDs, longitudes,
  números de bloque y correspondencia con autores. Incluye posts/tokens,
  candidatos y bloques seleccionados por autor, y los hashes de entrada.
- `data/features/roberta_frozen/checkpoints/`: un vector terminado por autor.
  Se escribe de forma atómica; al reanudar se reutilizan los autores completos
  y se recalcula como máximo el trabajo no terminado de otros autores.
- `data/features/roberta_frozen/E_train.npy`, `E_test.npy`: matrices finales,
  en el orden de los CSV de autores, con 1.288 y 323 filas.
- `rows_train.csv`, `rows_test.csv`, `manifest.json`: alineación, cobertura,
  modelo, revisión, muestreo, pooling, versiones, precisión y checksums.

Una extracción incompleta mantiene `complete=false`. Los notebooks rechazan
evaluarla; no convierten autores pendientes en falsos vectores cero. Un bloqueo
por directorio evita que dos procesos escriban la misma extracción a la vez.
Las cachés incompatibles se rechazan para evitar mezclar configuraciones.

Para otra cobertura se pueden usar `--max-blocks`, `--max-tokens` y `--seed`,
eligiendo otros directorios de bloques y embeddings. Los tres notebooks de esta
serie comparten siempre la misma extracción 64×512.

## Uso en validación

El encoder está congelado y la normalización L2 actúa sobre cada autor por
separado; no aprende vocabulario, IDF, PCA ni escalado entre autores. Por ello
sus embeddings se pueden precomputar para todos. Ridge y cualquier parámetro
supervisado se ajustan dentro de los folds. Los TF-IDF siguen reajustando
vocabulario e IDF exclusivamente con su entrenamiento correspondiente.

Pruebas:

```sh
uv run python -m unittest discover -s features/tests -v
uv run python -m unittest discover -s baselines/tests -v
```
