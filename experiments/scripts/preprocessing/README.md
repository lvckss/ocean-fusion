# Preprocesado del corpus Big Five

Implementación local sin dependencias externas. El proyecto utiliza Python 3.12
en un entorno gestionado por `uv`; la configuración está en el README principal.
Los CSV originales y el visor se conservan. No se modifican ni imputan etiquetas.

Desde la carpeta `P5`, para generar el corpus limpio y además una muestra de
hasta 2.000 publicaciones por autor:

```sh
uv run python preprocessing/preprocess.py --max-posts 2000
```

La versión actual es **v2**, cuya salida por defecto es `data/processed_v2/`.
`data/processed/` conserva la versión v1 utilizada en los experimentos ya
ejecutados. El programa rechaza sobrescribir una carpeta existente; para otra
ejecución se debe elegir una salida nueva mediante `--output-dir`.
Sin `--max-posts`, se genera únicamente el corpus completo limpio y sus auditorías.

En v2 se han retirado exactamente `inventory_mention` y
`personality_assessment_mention`: mencionar inventarios (MBTI, eneagrama,
IPIP, NEO, BFI, HEXACO, etc.) o tests genéricos de personalidad ya no basta
para excluir una publicación. Los demás filtros se conservan. Por ello, un
post sobre MBTI que también mencione un rasgo Big Five o un enlace bloqueado
puede seguir excluido por esa otra regla.

## Reglas y orden

1. Comprobar que los nombres de autores sean únicos y que cada post tenga un
   autor presente en train o test. Los nombres se conservan exactamente.
2. Detectar duplicados del texto original dentro de cada autor, conservando la
   primera aparición. Se usa BLAKE2b de 128 bits; su riesgo de colisión es
   despreciable, aunque no matemáticamente nulo. No se deduplica entre autores.
3. Retirar textos vacíos o compuestos exclusivamente por espacios.
4. Excluir posts completos que contengan menciones explícitas de rasgos,
   Big Five o determinados enlaces de cuestionarios/resultados. Se permiten
   menciones de inventarios y de tests genéricos de personalidad.
5. Sustituir URLs por `<URL>` y menciones `u/nombre`, `/u/nombre` o `@nombre`
   por `<USER>`. Se procura conservar la puntuación final de las URLs. Son
   heurísticas; no se garantiza reconocer todas las formas de escribir enlaces
   o menciones. Los nombres de autor no se utilizan como características.

Se mantienen mayúsculas, puntuación, negaciones, pronombres, idiomas,
entidades HTML, saltos de línea y publicaciones breves. No hay stemming,
eliminación de stopwords, traducción ni selección psicológica de mensajes.

Las reglas de exclusión son una implementación propia inspirada en los
apartados 2.5, 2.6 y 7.A de `Informe_BigFive.pdf`; no reproducen un detector
original cuyo código no está en esta carpeta. La versión v2 retira las dos
reglas indicadas por el usuario. El filtro restante todavía elimina
también conversaciones legítimas (por ejemplo, usos cotidianos de “openness”).
No demuestra que se hayan detectado todas las revelaciones. Las reglas exactas
se guardan en `summary.json`.

## Archivos generados

| Archivo | Contenido |
|---|---|
| `posts_clean.csv` | Todos los posts conservados y normalizados |
| `posts_sample_2000.csv` | Muestra opcional, hasta 2.000 posts limpios por autor |
| `excluded_posts.csv` | Identificador del post excluido, autor, motivo y referencia al primer duplicado cuando corresponda |
| `authors_summary.csv` | Conteos por autor, conjunto train/test, tasa de duplicación y cantidad de texto conservado; incluye autores sin posts |
| `summary.json` | Totales, autores que quedan sin texto, reglas, configuración, semilla y hashes SHA-256 de los originales |

Los dos archivos de posts tienen columnas `source_post_id,username,body`.
`source_post_id` es el número del registro de datos original, empezando en 1 y
excluyendo la cabecera; no es una fecha ni una característica para entrenar.
La lectura completa de un post excluido se hace en el CSV original por ese
número de registro, usando un lector CSV, no por número de línea física.

Los motivos de exclusión son mutuamente excluyentes: primero duplicados,
después vacíos y después la primera regla de revelación que coincida. Por tanto,
un duplicado de un resultado de test se cuenta como duplicado.

Los autores y etiquetas originales siguen en `data/authors_train.csv` y
`data/authors_test.csv`. La ausencia de filas de un autor en los posts limpios
no elimina al autor del problema. `authors_summary.csv` conserva los 1.611
autores de estos archivos y permite identificar esos casos.

Las matrices y embeddings de `data/features/`, modelos de `data/baselines/` y
salidas de los notebooks 01–07 en la raíz de `notebooks/` corresponden a v1.
Se conservan para comparar y no se recalculan al generar v2. Los experimentos
v2 usan `notebooks/v2/`, `data/features_v2/` y `data/baselines_v2/`, junto con
las estadísticas de autores v2, evitando mezclar cachés entre versiones.

La regeneración v2 conserva los 2.804.122 posts admitidos en v1 con idéntico
contenido y recupera otros 10.190 (8.352 de train y 1.838 de test), hasta
2.814.312. Afecta a 445 autores. Otros 40 posts antes excluidos por las reglas
retiradas siguen fuera por contener un enlace bloqueado. La comparación completa
está en `data/processed_v2/comparison_v1.json` y los identificadores recuperados
en `data/processed_v2/restored_posts.csv`. Se verificaron también los originales,
las etiquetas y la pertenencia y el límite de la nueva muestra de 1.239.140 posts.

## Muestra de hasta 2.000 posts

Muestreo uniforme mediante prioridades pseudoaleatorias BLAKE2b por autor y
registro, con semilla fija `20261207`, sin reemplazo ni etiquetas. Cada autor
conserva `min(2000, posts_limpios)` publicaciones. El archivo conserva el orden
original de los registros seleccionados, que no debe interpretarse como
cronología. La semilla puede cambiarse mediante `--seed`.

Esta muestra es una referencia reproducible para comparar presupuestos de texto.
No selecciona posts significativos para cada rasgo ni fuerza cuotas por rasgo.
El corpus completo limpio queda disponible para TF-IDF y futuras selecciones.

## Uso en entrenamiento

- Separar autores antes de ajustar vocabulario, IDF, escaladores o selectores
  supervisados; estos pasos no se realizan en este preprocesado.
- Agregar y evaluar por autor, conservando los que no tienen texto.
- Ignorar únicamente las etiquetas ausentes al calcular la pérdida.
- Las columnas de auditoría, identificadores y nombres no son automáticamente
  características de entrenamiento. La tasa de duplicación es una candidata
  que debe validarse.

## Verificación

```sh
uv run python -m unittest discover -s preprocessing/tests -v
```

Las comprobaciones cubren conservación del estilo y los idiomas, revelaciones,
duplicados por autor, etiquetas ausentes y ceros, autores sin posts,
reproducibilidad de la muestra, integridad de originales y rechazo de autores
desconocidos sin publicar una salida parcial.
