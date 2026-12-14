# Análisis del código de Alejandro para Big Five

Revisión del 9 de diciembre de 2026. Destinatario: cualquier agente que continúe el proyecto TECLIN BIG FIVE P5 sin acceso a la conversación original. El usuario pidió analizar primero el trabajo de Alejandro, comprender sus mejores métricas y documentar profundamente los hallazgos antes de trasladar cambios al proyecto.

La principal señal de mejora en su evolución experimental es la representación explícita del MBTI: cuatro ejes autodeclarados y cuatro ejes construidos con menciones de tipos. Sus predicciones guardadas reproducen un RMSE medio de **27.929379**. Sin embargo, utiliza otro corpus, otras particiones, preprocesamiento ajustado conjuntamente sobre train y test y selección de configuraciones sobre la misma CV que publica. La diferencia respecto a nuestro resultado no es todavía una comparación controlada.

La revisión no modificó su código, nuestro corpus ni los modelos existentes. Se inspeccionaron los cinco scripts principales, los doce notebooks, sus funciones comunes, los dos scripts históricos, logs y artefactos. Las comprobaciones ejecutadas fueron lecturas, recálculos de métricas y una prueba sintética aislada de la función de Ridge; no se reprodujo el entrenamiento completo ni se descargó ningún encoder.

## Rutas para continuar

Raíz de nuestro proyecto:

```text
/home/lvcks/Documents/CUARTO/TECLIN/P5
```

Directorio entregado por Alejandro:

```text
/home/lvcks/Documents/CUARTO/TECLIN/p5-alejandro
```

**Raíz real de su código extraído**, con dos niveles llamados `variantes_finales`:

```text
/home/lvcks/Documents/CUARTO/TECLIN/p5-alejandro/variantes_finales/variantes_finales
```

Archivo original entregado:

```text
/home/lvcks/Documents/CUARTO/TECLIN/p5-alejandro/variantes_finales.zip
```

No confundir `P5` con `p5-alejandro`. En este informe, `ALE/` abrevia la raíz real de su código; `P5/` abrevia nuestro proyecto. Son abreviaturas de lectura, no variables de entorno ni rutas existentes con esos nombres.

La [instantánea verificable de la revisión](audits/alejandro_20261209.json) contiene rutas absolutas, tamaño y SHA256 de los 95 archivos entregados, huella del ZIP, dimensiones de matrices, métricas recalculadas y comprobaciones de identidad del test. Las huellas identifican los archivos recibidos; no certifican qué versión de cada script produjo originalmente cada caché.

### Código de Alejandro

| Ruta desde ALE | Función y puntos de lectura |
| --- | --- |
| [README.md](../../p5-alejandro/variantes_finales/variantes_finales/README.md) | Evolución, resultados declarados y orden de reproducción. |
| [1_kernels.py](../../p5-alejandro/variantes_finales/variantes_finales/1_kernels.py) | Carga de originales, selección de posts, TF-IDF, estilo y MBTI. Líneas 19–29: población; 40–51: selección; 53–68: ajuste global de transformaciones. |
| [2_variantes.py](../../p5-alejandro/variantes_finales/variantes_finales/2_variantes.py) | Protocolo, entrenamiento, selección acumulativa y CSV. Líneas 19–22: folds; 24–33: Ridge; 92–99, 126–140 y 193–198: selección con la CV publicada. |
| [3_embeddings.py](../../p5-alejandro/variantes_finales/variantes_finales/3_embeddings.py) | BGE congelado, muestreo de hasta 2000 posts, CLS normalizado y media más desviación. |
| [4_autodescripciones.py](../../p5-alejandro/variantes_finales/variantes_finales/4_autodescripciones.py) | Quince grupos de patrones y conteos por autor; también guarda número de posts. |
| [5_menciones_y_autodescriptivos.py](../../p5-alejandro/variantes_finales/variantes_finales/5_menciones_y_autodescriptivos.py) | Conteos de tipos MBTI, ejes y corpus adicional de posts seleccionados por patrones. |
| [notebooks/comun.py](../../p5-alejandro/variantes_finales/variantes_finales/notebooks/comun.py) | Funciones compartidas de los doce notebooks. Ajusta kernels, crea OOF y guarda entregas. |
| `notebooks/01_tfidf.ipynb` a `notebooks/12_autodescripciones.ipynb` | Variantes acumulativas ya ejecutadas, con métricas y comparación de sus CSV. |
| [evolucion.csv](../../p5-alejandro/variantes_finales/variantes_finales/evolucion.csv) | Tabla de resultados y pasos aceptados o descartados. |
| `cache/descartado/2_variantes_antes_de_reordenar.py` | Versión histórica con referencias adicionales a `exp/`; no es el script vigente. |
| `cache/descartado/5_mezcla_con_v25.py` | Mezcla histórica con otra variante v25, dependiente de archivos externos ausentes. |

### Referencias de nuestro proyecto

| Ruta desde P5 | Uso |
| --- | --- |
| [data/README.md](../data/README.md) | Organización y disponibilidad local de datos. |
| `data/authors_train.csv`, `data/authors_test.csv` | Autores, orden de filas y etiquetas. |
| `data/posts_v2.csv` | Corpus bruto. El nombre `v2` no significa que sea nuestro corpus limpio de versión 2. |
| `data/processed_v2/summary.json`, `excluded_posts.csv` | Exclusiones históricas, reglas y deduplicación. |
| `data/processed_v3/summary.json`, `manifest.json`, `excluded_results.csv` | Corpus limpio actual y retirada adicional de resultados explícitos. |
| [experiments/scripts/preprocessing/preprocess.py](../experiments/scripts/preprocessing/preprocess.py) | Reglas históricas de exclusión y normalización. Consultar manifiestos antes de reproducir: el código fue reorganizado. |
| [experiments/scripts/preprocessing/bigfive_results.py](../experiments/scripts/preprocessing/bigfive_results.py) | Revisión posterior de revelaciones explícitas. |
| [bigfive/corpus.py](../bigfive/corpus.py) | Orden de rasgos, máscaras, autores y asignación de folds. |
| [bigfive/_estilo.py](../bigfive/_estilo.py) | Copia del extractor original de 85 características. No contiene las funciones nuevas de MBTI importadas por Alejandro. |
| [docs/semantic_mil.md](semantic_mil.md) | Nuestra rama semántica y su protocolo. |
| [docs/joint_semantic_fusion.md](joint_semantic_fusion.md) | Fusión conjunta de cinco ramas semánticas y validación. |
| [Informe de la fusión conjunta](../experiments/results/joint_semantic_fusion_v1/REPORT.md) | Resultados previos que motivan la comparación con Alejandro. |

## Contexto experimental y restricciones

Nuestro proyecto predice cinco puntuaciones por autor: `agreeableness`, `openness`, `conscientiousness`, `extraversion`, `neuroticism`, en ese orden. Hay 1288 autores de train, 323 de test y 36 etiquetas ausentes entre las 6440 posiciones de train: 6404 etiquetas observadas. Las etiquetas ausentes se enmascaran; no se imputan como cero. Los autores sin texto se conservan.

La referencia arquitectónica combina TF-IDF con Ridge y las características manuales con CatBoost, usando fusión por rasgo. También están terminados los experimentos semánticos sobre Big5 Personality MPNet, MPNet general, LUAR y Qwen3: mean pooling con Ridge, mean pooling con MLP, atención compartida y HTSA. Los encoders están congelados y hay embeddings individuales de todas las publicaciones del corpus limpio.

La última evaluación de fusión conjunta añadió LUAR Ridge, LUAR Shared, LUAR HTSA, LUAR MLP y Qwen3 Shared. Probó 68 variantes con dos bases, dos modalidades de pesos y ablaciones. Como referencias de contexto:

| Configuración nuestra | RMSE medio | RMSE global |
| --- | ---: | ---: |
| TF-IDF más estilometría | 28.975749 | 29.008213 |
| Fusión previa con LUAR Shared | 28.889160 | 28.921221 |
| Fusión conjunta sobre esa base con pesos globales | 28.868098 | 28.900044 |
| Mejor estimación puntual de la fusión conjunta, partiendo de TF-IDF más estilo | 28.857863 | 28.890499 |

La última mejora respecto a la referencia previa más fuerte tiene intervalos que incluyen cero. HTSA no mostró aportación condicional útil con Shared ya presente: peso global cero en todos los folds y ausencia de mejora en las ablaciones por rasgo. Esto motivó investigar señales explícitas y representaciones manuales antes de añadir más complejidad de atención.

Las condiciones vigentes para cualquier futura integración son conservar particiones, máscaras y evaluación anidada; ajustar transformaciones solo en el entrenamiento correspondiente; no seleccionar con etiquetas externas o de test; preservar los resultados anteriores. El usuario ha permitido conservar MBTI, eneagrama y conversaciones generales sobre tests, excluyendo resultados explícitos del Big Five. La diferencia entre esa intención y el filtrado histórico efectivo se explica más abajo. Esta revisión no autoriza por sí misma reconstruir el corpus ni lanzar una nueva batería.

## Arquitectura de Alejandro

### Combinación de representaciones mediante kernels

Cada autor se representa por varios bloques. Para un bloque lineal `X`, calcula `K = X @ X.T`, una matriz de 1611 por 1611 que incluye train y test. Combina bloques sumando kernels ponderados y ajusta una Ridge por rasgo. Con bloques lineales, sumar `w_i * X_i @ X_i.T` equivale a concatenar `sqrt(w_i) * X_i` y entrenar una única Ridge con la regularización e intercepto correspondientes.

Por tanto, el peso de un kernel **no es un porcentaje de la predicción final**. Cambia la escala del bloque y su regularización relativa en un ajuste conjunto. Es distinto de nuestro late fusion, donde se mezclan predicciones ya calculadas. El kernel RBF de estilo introduce además una relación no lineal entre perfiles.

`kfit` centra el kernel y las etiquetas con los autores de entrenamiento del rasgo y calcula la solución mediante descomposición espectral. Una comprobación sintética con 36 muestras, 12 variables, 24 muestras de entrenamiento, semilla 413 y alpha 0.3 coincide con `sklearn.linear_model.Ridge` hasta **2.71e-14** de diferencia máxima. Esto valida esa operación aislada; no valida el protocolo completo.

### Representaciones utilizadas

1. **TF-IDF general.** Palabras de 1–2 gramas y caracteres `char_wb` de 2–5 gramas, hasta 200000 características por bloque, `min_df=3`, `sublinear_tf=True`. Mezcla ambos kernels al 50 %. Para caracteres trunca cada documento de autor a los primeros 3000000 de caracteres.
2. **Estilo lineal.** Matriz de 1611 por 85, transformada con `log1p(100 * clip(features, 0, inf))` y StandardScaler. Su kernel tiene peso 0.0005. No puede auditarse completamente la extracción porque falta la versión de `estilo.py` utilizada.
3. **Selección de publicaciones.** Calcula puntuaciones léxicas por rasgo y selecciona hasta 1000, 2000 o 3000 posts por autor. Los autores con menos posts conservan todos. También compara una selección distinta por rasgo. El funcionamiento interno exacto del balanceo está en `seleccion.py`, ausente del paquete. El estilo sigue utilizando el conjunto general de publicaciones.
4. **MBTI autodeclarado.** Matriz de 1611 por 4, atribuida a ejes I–E, N–S, T–F y J–P. La documentación menciona expresiones como `I'm an INFP`, `INTJ here` o `as an ENFP`. La implementación exacta de esta detección y su suavizado no está entregada. El kernel tiene peso 0.03.
5. **Menciones MBTI.** Detecta los 16 tipos con una expresión regular que admite plural con `s`, en cualquier contexto. Por eje calcula `(a - b) / (a + b + 1)`. Añade un quinto eje con introversión y extroversión detectadas mediante patrones importados del módulo ausente. El peso seleccionado es 0.03.
6. **Estilo no lineal.** QuantileTransformer a distribución normal, estandarización y kernel `exp(-gamma * distancia_cuadrada / mediana_distancias)`. Selecciona gamma 2, peso 0.1 y alpha 0.3 en la trayectoria guardada.
7. **Árboles.** HistGradientBoosting sobre estilo, MBTI autodeclarado y menciones: 300 iteraciones, learning rate 0.04, 15 hojas, mínimo 20 muestras por hoja, regularización L2 1. La mezcla seleccionada usa 90 % de Ridge y 10 % de árboles.
8. **MBTI predicho.** Cuatro regresiones auxiliares desde el TF-IDF seleccionado a los ejes autodeclarados, con alpha 0.1. Usa 10 folds auxiliares para predecir autores con eje observado y todos los observados para predecir los demás. Genera esta representación también para autores que sí declaran su tipo; no solo para los que no lo declaran. El kernel adicional usa peso 0.1.
9. **TF-IDF de posts autodescriptivos.** Otro bloque de palabras y caracteres sobre posts que contienen patrones como `I am`, `I feel`, `I like`, `myself`, pero también `personality`, `anxiety` y términos de introversión o extroversión. El peso seleccionado es 0.4.
10. **BGE.** `BAAI/bge-base-en-v1.5` congelado, hasta 2000 posts aleatorios por autor con semilla 0; primeros 2000 caracteres y máximo 256 tokens por post. Extrae CLS, normaliza cada vector y concatena media y desviación por autor: 1611 por 1536. Usa inferencia FP16 en CUDA cuando está disponible, batch 256 y orden por longitud. Las desviaciones de un único post se rellenan con cero. El kernel adicional tiene peso 0.05.
11. **Autodescripciones.** Quince categorías de patrones: ansiedad, depresión, diagnóstico, terapia, trastornos, emoción negativa, emoción positiva, extraversión positiva y negativa, responsabilidad positiva y negativa, amabilidad positiva y negativa, apertura positiva y negativa. Cuenta posts con alguna coincidencia por categoría. El modelo concatena `log1p(conteo)` e indicador de presencia, estandariza y añade un kernel con peso 0.01.

El script BGE codificó **1270592 publicaciones**, según el log. El tiempo registrado fue 5145 segundos; no es una medición de rendimiento en nuestra GPU. No guarda representaciones individuales ni checkpoints intermedios: conserva únicamente la agregación final y perdería la extracción si se interrumpe antes de guardarla. No contiene atención, MIL, fine tuning ni extracción con un LLM.

## Métricas declaradas y comprobadas

### Evolución publicada

La columna CV es la media de los cinco RMSE por rasgo y de las tres semillas. Cada rasgo se evalúa con sus etiquetas observadas. No es el RMSE global sobre todas las celdas ni el RMSE de promediar predicciones de las tres semillas.

| Paso | Incorporación acumulativa | RMSE medio CV | Cambio respecto al paso conservado anterior |
| --- | --- | ---: | ---: |
| 01 | TF-IDF general | 29.172 | — |
| 02 | Estilo lineal | 29.070 | -0.102 |
| 03 | Selección balanceada de 2000 posts | 29.067 | -0.003 |
| 04 | MBTI autodeclarado | 28.378 | -0.689 |
| 05 | Menciones MBTI | 28.148 | -0.230 |
| 06 | Selección balanceada de 1000 posts | 28.131 | -0.017 |
| 07 | Estilo no lineal y nueva regularización | 28.034 | -0.097 |
| 08 | Mezcla con árboles | 28.018 | -0.016 |
| 09 | MBTI predicho | 28.003 | -0.015 |
| 10 | TF-IDF autodescriptivo | 27.970 | -0.033 |
| 11 | BGE | 27.947 | -0.023 |
| 12 | Autodescripciones | 27.929 | -0.018 |

Las alternativas descartadas fueron selección por rasgo, 28.158, y selección balanceada de 3000 posts, 28.147, comparadas en sus posiciones correspondientes de la secuencia. No constituyen controles contra el modelo final.

La reducción publicada total es 1.243 puntos. Los dos pasos MBTI explican 0.919 puntos de esa trayectoria, aproximadamente el 74 %. Esta proporción depende del orden de incorporación y no mide una aportación causal ni una ablación independiente. El salto de estilo no lineal modifica también alpha, por lo que su diferencia no aísla únicamente el kernel.

### Recalculo de las predicciones finales

Fuente: `ALE/cache/final_estado.npz`, claves `O`, `P`, `alpha` y `b`. `O` tiene dimensiones `[3 semillas, 5 rasgos, 1288 autores]`, `P` tiene `[323, 5]`, alpha es 0.3 y la fracción de Ridge es 0.9.

| Métrica | Valor recalculado |
| --- | ---: |
| RMSE medio, promedio de semillas | 27.9293791884 |
| RMSE global, promedio de semillas | 27.9724271802 |
| Amabilidad, promedio de semillas | 28.7575512021 |
| Apertura, promedio de semillas | 26.5736683055 |
| Responsabilidad, promedio de semillas | 28.0826167003 |
| Extraversión, promedio de semillas | 26.0002033893 |
| Neuroticismo, promedio de semillas | 30.2328563448 |

| Semilla | RMSE medio | RMSE global |
| --- | ---: | ---: |
| 42 | 27.9041144866 | 27.9476943087 |
| 7 | 27.9728590828 | 28.0164451907 |
| 123 | 27.9111639958 | 27.9531420410 |

La desviación típica muestral entre los tres RMSE medios es 0.0378193. No es un intervalo de confianza ni incorpora la selección de configuraciones. Las posiciones de etiquetas ausentes contienen ceros de inicialización en `O`: deben enmascararse y no tratarse como predicciones válidas o valores reales.

Los doce CSV principales tienen 323 filas, predicciones finitas y el mismo orden de `username` que nuestro test. La diferencia máxima entre `P` final y `12_autodescripciones.csv` es **0.0000544338**, compatible con las pequeñas discrepancias que muestran los notebooks. El paquete no contiene un manifiesto de IDs de filas para todas las matrices de entrenamiento; el recálculo coincide con la tabla al asumir el orden de nuestros autores.

El README menciona un 29.18 de leaderboard para una variante previa y estima 28.0–28.2 para la final. No hay un resultado externo comprobado de la variante final en el paquete. No presentar esa estimación como una puntuación obtenida en test.

## Comparación de los corpus

### Recuentos

Los recuentos brutos se verificaron recorriendo `P5/data/posts_v2.csv` y asignando cada username a train o test.

| Conjunto | Train | Test | Total |
| --- | ---: | ---: | ---: |
| Bruto original | 2589237 | 536121 | 3125358 |
| Vacíos o solo espacios en el bruto | 48 | 5 | 53 |
| Bruto sin vacíos, conforme al filtro mostrado por Alejandro | 2589189 | 536116 | 3125305 |
| Nuestro corpus limpio actual | 2337139 | 477148 | 2814287 |
| Diferencia entre bruto sin vacíos y nuestro limpio | 252050 | 58968 | 311018 |

Su log registra 3125305 posts y sus scripts eliminan únicamente vacíos antes de construir los bloques generales. El reparto por split de esa fila se reconstruye sobre nuestro original; el archivo bruto de Alejandro no está incluido para comparar su SHA256. La igualdad del total y la correspondencia del test apoyan esa reconstrucción, sin sustituir una huella de su fuente.

El total disponible no es el total utilizado por cada representación. Sus TF-IDF seleccionados limitan el número de posts por autor; el estilo y las menciones parten del conjunto general; BGE selecciona hasta 2000 aleatorios. Por eso no resumir su modelo final como «solo usa 1000 posts».

### Nuestro filtrado efectivo

La versión 2 eliminó, por motivo exclusivo registrado:

| Motivo | Posts |
| --- | ---: |
| Duplicados dentro del mismo autor | 306853 |
| Vacíos después de clasificar duplicados | 34 |
| Mención de rasgos Big Five | 3284 |
| Mención de Big Five o Big 5 | 746 |
| Determinados enlaces de tests | 129 |

Los **4030** posts de las dos reglas de menciones son categorías exclusivas de auditoría. Los 746 no son un recuento exhaustivo de todas las apariciones literales de Big Five en el bruto: una publicación que también contiene un rasgo puede haberse asignado antes a `trait_mention`, y un duplicado puede haberse asignado a deduplicación.

La auditoría de los 53 vacíos brutos confirmó que 19 se clasificaron como duplicados y 34 como `empty_text`. No sumar 53 vacíos a las exclusiones anteriores: se contarían esos 19 dos veces.

La versión 3 parte del corpus limpio v2 y retira **25 posts adicionales** de 16 autores: 21 de train y 4 de test. Las categorías de motivos de esos 25 pueden solaparse porque un post puede activar varias banderas. El resultado pasa de 2814312 a 2814287 posts. Se conservan 31 autores vacíos en train y 11 en test.

La normalización sustituye URLs por `<URL>` y menciones a usuarios por `<USER>` conservando el resto del texto, incluidos mayúsculas, puntuación y negaciones. La deduplicación es dentro de cada autor, no entre autores. No se aplica un límite de posts al corpus limpio general.

### Diferencia entre la intención y la herencia del corpus

El usuario decidió conservar MBTI, eneagrama y conversaciones genéricas sobre tests, y excluir revelaciones explícitas del Big Five. Sin embargo, la versión 3 **no restauró** las exclusiones amplias heredadas de v2. Por eso no es exacto describir el corpus actual completo como «solo elimina resultados explícitos».

Las reglas heredadas eliminan publicaciones que contienen términos como `openness`, `conscientiousness`, `neuroticism` o `Big Five`, aunque sean discusiones sin una puntuación propia. La regla de enlaces incluye `16personalities.com`, por lo que también puede retirar alguna publicación útil sobre MBTI. La restauración de menciones genéricas de inventarios en v2 no eliminó estas reglas distintas.

Esta diferencia puede afectar a la comparación con Alejandro y merece una ablación controlada. Su tamaño no demuestra que explique la diferencia de RMSE. No reconstruir ni sustituir el corpus vigente silenciosamente: una comparación nueva debe versionar el corpus, preservar los folds y dejar intactos los experimentos previos.

## Diferencias de validación

### Selección y evaluación sobre la misma CV

Alejandro usa KFold de cinco folds repetido con semillas 42, 7 y 123. No hay bucle interno independiente. Escoge pesos de menciones, cantidad de posts, gamma del RBF, alpha, mezcla con árboles y pesos de bloques adicionales con los resultados de esa misma CV. Conserva pasos cuando mejoran esa media y publica la trayectoria elegida.

Esto hace optimista la cifra usada para seleccionar, en una magnitud que no se ha medido. Las tres semillas ayudan a observar sensibilidad a particiones, pero no convierten esa selección en evaluación anidada. El README reconoce optimismo en los pasos posteriores, aunque la selección de menciones y cantidad de posts ya aparece antes.

Las diferencias pequeñas, como 0.015–0.033 puntos, requieren especialmente una evaluación externa al ajuste de sus pesos. No hay base para atribuir todo el salto MBTI a este sesgo ni para asumir que se conserva íntegro.

### Transformaciones ajustadas antes de separar folds

`1_kernels.py` concatena los autores de train y test y ajusta TF-IDF sobre todos sus documentos. El vocabulario, `min_df`, las características seleccionadas e IDF utilizan por tanto información de validación y test. El escalador de estilo se ajusta sobre los 1611 autores.

`2_variantes.py` y `notebooks/comun.py` también ajustan QuantileTransformer, StandardScaler de BGE y StandardScaler de autodescripciones sobre todos los autores. La mediana de distancias RBF y algunas normalizaciones de kernels se determinan antes de separar los folds.

Es una construcción transductiva. No equivale a utilizar las etiquetas Big Five del test, pero incumple nuestro protocolo de ajustar transformaciones únicamente con el entrenamiento de cada partición. La solución es reconstruir esos bloques dentro de cada fold, también dentro de la calibración interna. Separar luego las filas de un kernel ya calculado no deshace el ajuste global del vocabulario, IDF o escaladores.

El mero cálculo `X @ X.T` con filas de train y test no causa por sí mismo el problema cuando `X` procede de una representación fija y permitida. El problema aquí son los ajustes globales de los que depende `X` y la selección posterior con la CV evaluada.

### Particiones distintas por rasgo

Para cada rasgo, primero obtiene los autores con etiqueta y después ejecuta KFold sobre esa lista. Como las máscaras son distintas, un mismo autor puede pertenecer a folds diferentes en distintos rasgos. Con semilla 42, respecto a los folds de amabilidad hay discrepancias en 913 autores para apertura, 374 para responsabilidad, 820 para extraversión y 900 para neuroticismo, contando solo autores con ambas etiquetas.

Esto es compatible con entrenar y evaluar regresores independientes, pero no coincide con nuestros folds por autor compartidos entre rasgos, cuya semilla de referencia es 20261125. Sus OOF no pueden injertarse en nuestra fusión anidada como si procedieran de nuestras particiones. Para reutilización válida hacen falta predicciones reconstruidas con el aislamiento externo e interno correspondiente, no solo reordenar un CSV.

### Predictor auxiliar de MBTI

`mbti_predicho` utiliza los ejes derivados del texto de los 1611 autores. Sus diez folds auxiliares no están subordinados a los folds externos Big Five. Así, las autodeclaraciones de autores de validación y test pueden intervenir en el entrenamiento auxiliar de representaciones de otros autores.

Son etiquetas auxiliares derivadas de texto, no puntuaciones Big Five externas. La distinción importa: no describirlo como un uso demostrado de los objetivos del test. Para respetar nuestro protocolo inductivo, el predictor auxiliar debe entrenarse dentro del train externo y producir representaciones con el cruce interno apropiado.

El código usa cero para identificar un eje MBTI no observado. Sin el extractor original no puede distinguirse si cero representa exclusivamente ausencia o también evidencia exactamente equilibrada. Cualquier traslado debe conservar explícitamente una máscara de observación y estudiar esa ambigüedad.

### Resultados explícitos presentes en el texto

Los scripts entregados leen el bruto y no aplican nuestro filtro de resultados. El bruto del proyecto contiene publicaciones que nuestra revisión excluyó por listas OCEAN, resultados propios y códigos SLOAN. Las representaciones de texto y los patrones autodescriptivos podrían conservar esa información.

Esto es un riesgo de contaminación por revelación del objetivo, diferente del uso del test durante el ajuste de transformaciones. No se ha medido su contribución a las métricas de Alejandro. MBTI autodeclarado o conversaciones sobre personalidad, por sí solos, no son una infracción de la política de corpus acordada con el usuario; la exclusión pedida se refiere a resultados explícitos del Big Five.

### La estimación de ruido del test

El script selecciona 323 autores sin reemplazo de las predicciones OOF de la primera semilla, repite 2000 veces y observa aproximadamente 0.37 de desviación en el RMSE medio. Esto es un estudio de variación por composición de una muestra OOF. No es un test externo, no usa predicciones promediadas de las semillas, no reentrena y no corrige selección ni contaminación. No convertir ese 0.37 en un intervalo de confianza del leaderboard ni usarlo para garantizar una puntuación futura.

## Información que podrían aportar las características

### MBTI explícito

La matriz autodeclarada tiene cobertura no nula en el 32.6863 % del train y el 29.4118 % del test. Los cuatro ejes de menciones tienen cobertura no nula en el 41.7702 % del train. Estas coberturas se verificaron sobre los arrays, no solo sobre el README. Un eje con menciones equilibradas puede valer cero aunque haya menciones, por lo que la cobertura definida por valor no nulo no es idéntica a «mencionó algún tipo».

La hipótesis principal es que los ejes explícitos evitan diluir una señal pequeña pero informativa entre miles de posts. Nuestras categorías léxicas normalizadas por todo el texto y nuestros embeddings contienen otra representación de esa información; eso no garantiza que un regresor con 1288 autores recupere el mismo contraste con igual facilidad.

Las menciones generales también pueden referirse a amistades, parejas, personajes o discusiones. Su posible valor predictivo no convierte una mención en una autodeclaración ni los pesos aprendidos en una explicación causal. Deben mantenerse bloques separados y controles de presencia, orientación, frecuencia y cobertura.

### Autodescripciones y cantidad de texto

Aunque `autodesc.npz` guarda `n`, el modelo no divide `C` por ese número. Utiliza el logaritmo de los conteos y presencia. La probabilidad de observar al menos una coincidencia aumenta con la cantidad de publicaciones.

En train, la correlación entre `log1p(n_posts)` y `log1p(conteo)` es aproximadamente 0.675 para emoción positiva, 0.618 para emoción negativa y 0.592 para apertura positiva. Esto demuestra una dependencia importante de actividad en esas características, no que su señal predictiva proceda exclusivamente de ella.

Un control útil compararía conteos, tasas por post, presencia y volumen de actividad como bloque separado. Para autores vacíos debe existir un denominador seguro y una máscara de ausencia, en lugar de eliminar al autor. Los arrays existentes tienen 29 autores de train y 10 de test sin posts brutos; nuestro filtrado deja 31 y 11 sin texto limpio.

Los patrones pueden detectar citas o declaraciones de otra persona y no modelan completamente contexto, negación o temporalidad. La selección `R_SELF` incluye palabras generales como `personality` y `anxiety`, por lo que describe un subconjunto temático con muchas autodescripciones, no una extracción validada de afirmaciones propias.

### BGE y agregación

La mejora publicada al añadir BGE es 0.023 puntos en un ensemble ya fuerte y tras seleccionar su peso. No hay en esta secuencia un BGE aislado bajo nuestro protocolo. No permite concluir que BGE sea superior a LUAR, Qwen3 o MPNet, ni que media más desviación sea la causa del cambio.

La agregación media más desviación es una idea sencilla que merece control con representaciones compatibles, pero deben igualarse corpus, publicaciones disponibles, truncamiento y evaluación. Los embeddings agregados entregados no permiten retirar un post filtrado ni cambiar el pooling sin repetir la extracción de ese modelo. Nuestros memmaps individuales sí permiten esas operaciones sin volver a ejecutar los encoders actuales.

## Reproducibilidad y artefactos históricos

### Dependencias que faltan

El ZIP no contiene `estilo.py`, `seleccion.py`, `posts_counts_orig.csv`, `authors_train.csv`, `authors_test.csv` ni `posts_v2.csv`. Los tres últimos pueden corresponder al material de la asignatura, pero no hay una huella entregada de esas fuentes.

`estilo.py` debe proporcionar `features`, `mbti_autodeclarado`, `_R_INTRO` y `_R_EXTRO`; `seleccion.py` debe proporcionar `RASGOS`, `puntuar_posts` y `elegir_balanceado`. Nuestro extractor original no contiene las tres funciones nuevas de MBTI. No sustituirlo por intuición y llamar a eso una reproducción exacta.

También falta `cache/estilo_raw.npy`, aunque el script indica que lo guarda si reconstruye estilo desde cero. No hay un entorno bloqueado entregado. Los scripts esperan ejecutarse desde el proyecto original con esas dependencias, no desde cualquier directorio; `comun.py` calcula su raíz como `parents[2]`.

Con la extracción actual, `comun.py` buscaría autores en `p5-alejandro/variantes_finales/`, donde no están. No ejecutar los notebooks sin adaptar de forma explícita una copia o preparar las dependencias, porque además escriben CSV.

### Identidad e integridad

Se comprobaron los 25 arrays NPY de la raíz de `cache/`: tienen valores finitos. Los kernels tienen forma 1611 por 1611; estilo, 1611 por 85; MBTI, 1611 por 4; menciones, 1611 por 5; BGE agregado, 1611 por 1536. `autodesc.npz` contiene 1611 por 15 conteos. Las huellas y detalles están en el JSON de auditoría.

Las matrices principales no llevan sus usernames ni hashes de corpus, parámetros y autores. La existencia de un archivo se utiliza como condición para reutilizarlo. Por ejemplo, si existe `Kp_<nombre>.npy`, se omite también la construcción de caracteres sin comprobar que `Kc_<nombre>.npy` exista y corresponda al mismo corpus. Si existe `estilo.npy`, también se omite regenerar `mbti.npy`.

Estos controles pueden reutilizar cachés parciales o antiguas y no proporcionan recuperación atómica. No sobrescribir esos archivos durante una integración ni asumir que su mera existencia demuestra compatibilidad.

### Mezcla de versiones

Hay CSV históricos en `cache/csv_anteriores/` y `cache/csv_anteriores2/`, además de logs y OOF de otros experimentos. `oof_mezcla.npz` contiene `O11`, `O25` y un peso 0.2; su `O11` tiene RMSE medio 28.135551, distinto de la variante 11 vigente con 27.947. La etiqueta 11 no identifica el mismo modelo a través de todas las versiones.

`cache/final_K.npy` está presente, pero el script vigente `2_variantes.py` no lo guarda. La fecha interna del ZIP para ese kernel es anterior a `final_estado.npz`. No tratarlo como el kernel certificado de la variante final actual sin reconstruir y comprobar esa correspondencia.

El script descartado de mezcla espera claves `paso` y `variante` en `final_estado.npz`; el archivo vigente solo tiene `alpha`, `b`, `O` y `P`. También necesita `exp/` y otras entregas ausentes. No ejecutar ese script como parte del pipeline actual.

## Qué reutilizar y qué reconstruir

| Elemento | Utilidad inmediata | Condición para una evaluación compatible |
| --- | --- | --- |
| Scripts, patrones y configuración documentada | Comprender las hipótesis y diseñar controles | Conseguir los dos módulos ausentes para reproducir los extractores exactos. |
| Predicciones OOF existentes | Recalcular su propia CV y explorar errores dentro de su protocolo | No usarlas directamente como rama de nuestra fusión anidada. |
| CSV de test | Comparar identidades y predicciones entre sus variantes | No seleccionar modelos con etiquetas externas ni mezclar sin una evaluación de train válida. |
| Ejes MBTI y conteos por autor | Inspeccionar distribución y cobertura | Verificar orden y regenerarlos sobre el corpus común; conservar máscaras y conteos originales. |
| Kernels TF-IDF ya calculados | Auditoría exploratoria de la CV entregada | Reconstruir vectorizador e IDF dentro de cada train; recortar filas no corrige el ajuste global. |
| Estilo y kernels transformados | Entender escalas y estructura | Disponer de características sin transformar y ajustar escaladores dentro de cada train. |
| BGE agregado | Inspeccionar una representación fija de otro corpus y muestreo | No equivale a BGE sobre nuestro limpio ni permite filtrar posts individualmente. |
| Nuestros embeddings individuales actuales | Nuevos controles de agregación sin encoders | Mantener sus identificadores, corpus, particiones y normalización interna. |

No hay necesidad de generar nuevos embeddings para comprobar primero los ejes explícitos MBTI y los bloques manuales.

## Siguientes experimentos propuestos

Estas propuestas no están implementadas ni ejecutadas como parte de esta revisión.

1. **Completar la fuente.** Obtener la versión exacta de `estilo.py`, `seleccion.py` y el origen de `posts_counts_orig.csv`. Registrar hashes, nombres y orden de las 85 características, patrones de autodeclaración, signos de los ejes, suavizado y tratamiento de cero.
2. **Fijar el corpus común.** Empezar sobre nuestro limpio vigente para atribuir el efecto de representar MBTI. Diseñar separadamente una restauración de las exclusiones amplias heredadas, manteniendo el filtro de resultados explícitos. No cambiar ambas variables a la vez.
3. **Evaluar MBTI explícito.** Comparar referencia, referencia más cuatro ejes autodeclarados, referencia más menciones y referencia más ambos. Separar orientación, evidencia observada y cantidad. Seleccionar escala y regularización exclusivamente en la validación interna.
4. **Comparar integración conjunta y late fusion.** La suma de kernels de Alejandro corresponde a un ajuste conjunto. Probar ese principio y la fusión tardía con las mismas entradas y particiones antes de atribuir la mejora a un tipo de regresor.
5. **Controlar estilo no lineal.** Comparar con CatBoost y los controles existentes, reajustando las transformaciones y el kernel por train. Mantener el presupuesto comparable y aislar el cambio de alpha.
6. **Evaluar TF-IDF autodescriptivo.** Tratarlo como bloque adicional de selección de información. Comparar contra una muestra de tamaño semejante y revisar que no reincorpore resultados explícitos.
7. **Controlar autodescripciones.** Ablacionar familias, frecuencias, presencia y cantidad de texto. Revisar falsos positivos antes de ampliar patrones.
8. **Posponer nuevos encoders.** Solo si estas mejoras se sostienen, considerar BGE con una comparación de información y protocolo equivalentes. El salto principal entregado no procede de BGE.

Cada nueva comparación debería guardar OOF por autor con IDs y fold, métricas globales y por rasgo, diferencias pareadas por autor y fold, pesos de fusión y su estabilidad, cobertura de los ejes y resultados por disponibilidad de texto. Para nuevas fusiones hace falta calibración interna por cada fold externo; un único OOF de todo train no basta para ajustar y evaluar pesos en las mismas filas.

## Cómo comprobar los resultados sin entrenar

Ejecutar desde `P5/`, con el entorno existente. El siguiente comando solo lee el artefacto final y nuestras etiquetas; conserva las máscaras y calcula la media de métricas entre semillas.

```sh
CUDA_VISIBLE_DEVICES='' .venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd

source = Path('../p5-alejandro/variantes_finales/variantes_finales')
traits = ['agreeableness', 'openness', 'conscientiousness',
          'extraversion', 'neuroticism']
y = pd.read_csv('data/authors_train.csv')[traits].to_numpy()
mask = np.isfinite(y)
with np.load(source / 'cache/final_estado.npz') as data:
    oof = data['O']
    assert oof.shape == (3, 5, len(y))
    per_trait = []
    global_scores = []
    for prediction in oof:
        error = prediction.T - y
        per_trait.append(np.sqrt(np.nanmean(
            np.where(mask, error ** 2, np.nan), axis=0)))
        global_scores.append(np.sqrt(np.mean(error[mask] ** 2)))
    scores = np.asarray(per_trait)
    print('RMSE por rasgo:', dict(zip(traits, scores.mean(axis=0))))
    print('RMSE medio:', scores.mean())
    print('RMSE global medio entre semillas:', np.mean(global_scores))
PY
```

No importar `comun.py` como una biblioteca inocua: carga fuentes y matrices al importar. No ejecutar `2_variantes.py` para consultar resultados: vuelve a entrenar y sobrescribe CSV y estado. Para inspección estática usar lecturas de archivos, AST o lectura de JSON de notebooks, sin ejecutar sus celdas.

## Estado al entregar esta documentación

Está terminado el análisis de la fuente entregada y la comprobación de sus predicciones finales, dimensiones y CSV. Está identificada la diferencia de corpus y el filtrado heredado que afecta a nuestra interpretación. La instantánea de auditoría permite detectar cambios posteriores del paquete.

Quedan pendientes la fuente completa de los dos módulos, la reproducción bajo nuestras particiones y transformaciones internas, y cualquier medida del efecto de restaurar publicaciones. El próximo agente debe comenzar por esas dependencias y por el control MBTI, sin interpretar el 27.929 como una mejora ya demostrada de nuestro protocolo ni reutilizar OOF incompatibles para seleccionar una fusión.
