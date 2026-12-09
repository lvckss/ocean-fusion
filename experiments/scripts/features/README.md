# TF-IDF por autor: palabras y caracteres

El módulo adicional [`estilo.py`](estilo.py), recibido de un compañero, extrae
características léxicas y de escritura. Su uso y sus límites se describen al final.

Desde la raíz del proyecto:

```sh
uv run python features/tfidf.py
```

Utiliza `data/processed/posts_clean.csv` completo. Agrupa todos los posts de cada
autor, separados por un salto de línea, sin truncar los documentos. Las filas
respetan el orden de `authors_train.csv` y `authors_test.csv`. Los autores sin
texto se conservan con vectores cero. Solo el texto `body` entra en TF-IDF;
nombres, IDs, etiquetas y número de posts no se vectorizan.

Estos valores por defecto conservan la reproducción de los experimentos v1.
El nuevo preprocesado v2 está en `data/processed_v2/`. Para preparar sus TF-IDF
en otro directorio, sin mezclar versiones:

```sh
uv run python features/tfidf.py --posts data/processed_v2/posts_clean.csv --output-dir data/features_v2/tfidf_full
```

## Configuración inicial

| Parámetro | Palabras | Caracteres |
|---|---|---|
| Analizador | Palabras y contracciones | `char_wb`, fragmentos dentro de palabras con bordes |
| N-gramas | 1–2 | 3–5 |
| Máximo de características | 200.000 | 200.000 |
| Frecuencia mínima | 3 autores de entrenamiento | 3 autores de entrenamiento |
| Mayúsculas | Se convierte a minúsculas | Se conservan |
| TF | `1 + log(conteo)` para conteos positivos | Igual |
| IDF | Suavizado; aprendido solo en train | Igual |
| Normalización | L2 por autor | Igual |
| Matriz | CSR dispersa, float32 | Igual |

El tokenizador de palabras conserva pronombres de una letra como `I` y
contracciones como `don't` o `I'm`. No elimina stopwords. La puntuación se
representa en la vista de caracteres. Esta es una configuración inicial, no
una selección de hiperparámetros validada mediante RMSE.

## Archivos

La salida por defecto es `data/features/tfidf_full/`:

- `words/` y `chars/`, cada una con `X_train.npz`, `X_test.npz`,
  `vectorizer.joblib` y `vocabulary.csv` (índice, término e IDF).
- `rows_train.csv` y `rows_test.csv`: correspondencia entre fila y autor,
  fila original y cantidades de texto.
- `targets_train.npy`: cinco etiquetas por fila, en el orden de la práctica.
  Los valores ausentes siguen siendo NaN y los ceros son valores válidos.
- `target_mask_train.npy`: máscara booleana de etiquetas observadas.
- `folds.csv`: cinco particiones reproducibles por autor, semilla `20261125`.
- `manifest.json`: fuentes y SHA-256, parámetros, versiones, tamaños, valores
  no nulos, autores con vectores cero y tiempo de ejecución.

Las vistas se guardan separadas; todavía no se combinan ni se entrena ningún
regresor. No se generan predicciones ni resultados de RMSE.

## Validación sin contaminación entre particiones

**Las matrices por defecto están ajustadas con todo train y sirven para el
entrenamiento final. No se deben dividir sus filas para obtener una estimación
de validación cruzada:** el vocabulario y el IDF ya habrían visto la validación.

Para preparar una partición de validación independiente:

```sh
uv run python features/tfidf.py --fold 0 --output-dir data/features/tfidf_fold0
```

Se ajustan ambos vectorizadores exclusivamente con los cuatro folds de
entrenamiento; el fold de validación y el test solo se transforman. Se añaden
`X_validation.npz`, `rows_validation.csv`, `targets_validation.npy` y
`target_mask_validation.npy`. Repetir con `--fold 1` hasta `--fold 4` cuando se
evalúe un modelo. No se generan automáticamente las cinco particiones, para
evitar repetir ahora una extracción costosa sin entrenar todavía un modelo.

La función `fit_transform_split` también permite incorporar el ajuste dentro
de una pipeline de validación o búsqueda anidada. Las particiones se comparten
entre los cinco rasgos; se ignoran las etiquetas ausentes dentro de cada rasgo.

## Variante de hasta 2.000 posts

```sh
uv run python features/tfidf.py --posts data/processed/posts_sample_2000.csv --output-dir data/features/tfidf_2000
```

`--max-features` y `--min-df` permiten cambiar esos límites para ambas vistas.
El programa rechaza sobrescribir directorios existentes. Siempre se conservan
los originales y el preprocesado.

## Cargar matrices

```python
from pathlib import Path
import csv
import joblib
import numpy as np
from scipy.sparse import load_npz

root = Path('data/features/tfidf_full')
X_words = load_npz(root / 'words/X_train.npz')
X_chars = load_npz(root / 'chars/X_train.npz')
y = np.load(root / 'targets_train.npy')
mask = np.load(root / 'target_mask_train.npy')
with (root / 'rows_train.csv').open(newline='') as f:
    authors = list(csv.DictReader(f))
vectorizer = joblib.load(root / 'words/vectorizer.joblib')
```

## Pruebas

```sh
uv run python -m unittest discover -s features/tests -v
```

Incluyen ausencia de términos exclusivos de validación/test en el vocabulario,
IDF calculado solo con train, contracciones, pronombres, mayúsculas, puntuación,
autores sin texto, alineación de etiquetas y carga de los artefactos guardados.

## Características de estilo del compañero

`estilo.py` se conserva sin modificaciones respecto al archivo recibido.
`features(doc, n_posts_orig)` devuelve un diccionario de **85 características**:
14 categorías léxicas con prefijo `a_`, otras 52 con prefijo `b_` y 19 estadísticas
de escritura. Las categorías cuentan coincidencias de expresiones regulares
en inglés y las dividen por el número de elementos separados por espacios.
Incluyen pronombres, emociones, temas, MBTI, negación y expresiones informales;
pueden solaparse y no constituyen una distribución de probabilidades.

Las estadísticas incluyen puntuación, mayúsculas, dígitos, longitud media de
palabra, emoticonos, diversidad léxica, enlaces, citas, longitudes de posts y
logaritmos de longitud total y número original de posts. El extractor no entrena
un predictor ni calcula RMSE. Su integración y evaluación están en los notebooks
v2 21–31 y los adaptadores descritos más abajo.

```python
from features.estilo import features as extraer_estilo

doc = ' \n '.join(posts_del_autor)
vector = extraer_estilo(doc, n_posts_orig=len(posts_del_autor))
```

El separador debe ser exactamente espacio + salto de línea + espacio, porque el
módulo lo utiliza para recuperar las publicaciones. Internamente solo considera
los primeros 5.000.000 caracteres y calcula diversidad sobre los primeros
20.000 elementos. El significado de `n_posts_orig` debe fijarse al integrarlo:
el módulo usa directamente el conteo que reciba, aunque el texto se trunque.

Antes de evaluarlo conviene revisar el tratamiento de autores vacíos (algunas
estadísticas no quedan en cero), las coincidencias de los diccionarios manuales
y la compatibilidad con el corpus limpio: normalizar URLs o decodificar HTML
puede cambiar los contadores de `http` y `&gt;`. Cualquier escalado aprendido se
ajustará dentro de los folds, con las mismas particiones y máscaras existentes.

## Auditoría y matrices de estilo v2

```sh
uv run --locked --offline python -m features.estilo_dataset
```

`estilo_dataset.py` conserva el SHA-256 del archivo original
`35ced6d72ceef4dc8af2b583ce7d9046f0e7e2db34906560d9857cb356d33880`.
No modifica el extractor ni el corpus. Produce `data/features_v2/estilo_original/`
con matrices float64 de 85 columnas, correspondencia de autores, grupos de
columnas, perfiles descriptivos, auditoría y hashes. No pasa etiquetas al extractor.
`n_posts_orig` es el número de posts limpios antes del truncado por caracteres.
El adaptador pone a cero la fila de un autor sin texto; el predictor utiliza
el prior de su entrenamiento correspondiente, sin excluirlo ni imputar etiquetas.

Las frecuencias léxicas sí ajustan por cantidad de texto y son invariantes a
repetir el documento. Su denominador es el número de elementos separados por
espacios, por lo que `happy,happy` da dos coincidencias con denominador uno.
Las categorías se solapan. Hay comportamientos originales conocidos: `assessment`
entra en `a_swear` y `<3` aislado no entra en `b_love`. Estos hechos quedan
documentados y no se cambian silenciosamente en las ablaciones del original.

La auditoría incluye referencias a resultados, inventarios, patrones de varios
scores por letras y autoinformes MBTI. Son candidatos para revisión, no fugas
confirmadas. No se extraen etiquetas desde esos textos ni se visitan enlaces.
Se mantienen las exclusiones actuales de nombres Big Five y URLs de resultados.
MBTI/eneagrama y tests genéricos siguen permitidos en v2. Los ejemplos se guardan
localmente en `risk_examples.csv`; no se usan para seleccionar parámetros.

La revisión complementaria `features.estilo_leak_audit` encuentra listas con las
cinco letras O/C/E/A/N y resultados OCEAN con porcentajes que no elimina el filtro
actual. Guarda `estilo_ablation/leakage_review.json` y los candidatos para revisión
local. El estudio conserva v2 para reproducir los baselines, pero sus diferencias
no certifican mejoras libres de revelaciones. Antes de afirmar robustez frente a
este problema se requiere un corpus separado y la misma exclusión para todas las
representaciones. No se reconstruyen etiquetas a partir de esos textos.

El preprocesado conserva case, puntuación, espacios y entidades HTML; sustituye
URLs/menciones por marcadores. Por ello `http` pierde utilidad y los marcadores
inflan mayúsculas. El contador `http` todavía puede ser no nulo por cadenas
residuales: no representa el número de enlaces normalizados (388 autores train
presentan valores no nulos en el original). `estilo_marker_control.py` genera una variante independiente
en `data/features_v2/estilo_marker_control/`: cambia solo `url`, `caps`, `allcaps`.
Cuenta `<URL>` y resta las letras/palabras mayúsculas de los marcadores. Conserva
las otras 82 columnas y no recupera longitudes ni contenidos originales de URLs.
Tampoco corrige las reglas léxicas manuales ni la ambigüedad del separador interno.
Su comparación con las 85 originales es un control de compatibilidad, no una
sustitución del baseline. El notebook 29 prepara y evalúa esta variante.

## Corpus corregido y variantes controladas v3

`preprocessing.bigfive_results` deriva v3 de v2, aplicando el detector al cuerpo
original antes de anonimizar URLs. Excluye solo revelaciones explícitas Big Five:
listas O/C/E/A/N, resultados propios de inventarios, puntuaciones con adjetivos
y autoinformes SLOAN. Se conservan conversaciones y autoinformes MBTI/eneagrama.
SLOAN codifica dimensiones Big Five según el [manual del sistema](https://similarminds.com/sloan.html).
Las reglas no consultan etiquetas. Los cuerpos retenidos y su orden coinciden
con v2. La revisión local descarta dos falsos positivos de discusión general.
La versión final retira 25 posts de 16 autores: 21 train y 4 test. Conserva los
1.288/323 autores, las 36 ausencias de etiquetas y los 31/11 autores sin texto.

`features.estilo_v3` prepara cinco matrices de las mismas 85 columnas en
`data/features_v3/estilo/`. Reutiliza bit a bit el vector original de autores
sin exclusiones y recalcula los 16 afectados. El original del compañero sigue
intacto, verificado por SHA-256. Las correcciones son adaptadores separados:

- `markers`: cuenta `<URL>` y elimina las mayúsculas artificiales de marcadores.
- `regex`: evita prefijos incorrectos como `assessment`/`hello` en `a_swear` y
  reconoce el `<3` ya definido en `b_love`.
- `tokenization`: usa el tokenizador de palabras/contracciones de TF-IDF para
  frecuencias léxicas y estadísticas basadas en tokens, manteniendo las de
  caracteres y posts.
- `combined`: aplica conjuntamente las tres correcciones anteriores.

No se añaden columnas, categorías ni entradas a los diccionarios. Cada variante
se evalúa por separado con el mismo protocolo, sin elegir la mejor a partir del
score externo para producir después otra estimación supuestamente independiente.
Las familias de `estilo_families.py` son grupos descriptivos predefinidos y
disjuntos para interpretar SHAP, no nuevas características ni un selector.
