> Actualización 12/12/2026: Q1 BFI-2 completado y aceptado antes de implementar ROME. La arquitectura BFI-2 ya tiene sus 19 procedimientos completos y aceptados, con 120 contextos y 6480 referencias de checkpoints verificados. El control sin cuestionario Q0 global obtiene 28,89673; Q2 global 28,90077 y Q3 global 28,95952. No se demuestra una ventaja de las respuestas respecto al control Q0. [Informe completo](autonomy/research/results/ROME_BFI2_V6.md). La revisión v4 permite informes externos exploratorios sin optimizar sobre ellos ni reclamar confirmación independiente. P09 completo, otros inventarios, validación psicológica y consolidación final siguen pendientes. Las referencias siguientes al estado inicial y al sellado hasta P10 son históricas, subordinadas a esas revisiones.

# ROME para regresión Big Five: revisión y adaptación preregistrada

Revisión del 9 de diciembre de 2026. ROME queda **confirmado** como
[Ask, Answer, and Detect](https://arxiv.org/abs/2512.08814), no como otro método
homónimo. Se ha leído el paper v2 y el código oficial; no se han ejecutado sus
scripts, instalado dependencias, descargado modelos ni generado respuestas.
Ese estado inicial queda sustituido por la autorización de ejecución y las revisiones operativas posteriores.

La adaptación comienza por respuestas inferidas **sin etiquetas** como features
para Ridge y CatBoost. Esa comparación y su complementariedad deben terminar
antes de implementar la arquitectura completa. BFI-2 de 60 ítems entra como
alternativa principal de contenido Big Five; el cuestionario MBTI original y
el IPIP-50 previamente previsto se conservan como controles definidos de antemano.

## Fuentes inspeccionadas y alcance

- [Paper v2, 20/10/2026](https://arxiv.org/html/2512.08814v2), método, apéndices B/F.
- [Repositorio oficial, revisión 0827cf13c722a940a58b44fd0054b32bb5ced979](https://github.com/JasmineLyf/ROME/tree/0827cf13c722a940a58b44fd0054b32bb5ced979).
  Se inspeccionaron los 15 archivos de código/documentación/cuestionario de esa
  revisión; no se descargó `data/mbti_1.csv`, innecesario para estudiar el método.
- [BFI-2, artículo original y apéndice](https://www.colby.edu/wp-content/uploads/2013/08/Soto_John_2017.pdf),
  formulario y clave examinados; [información del laboratorio de autores](https://www.ocf.berkeley.edu/~johnlab/bfi).
- [Auditoría de revisión](audits/rome_20261209.json): revisión, archivos, hashes,
  decisiones y diferencias respecto al plan anterior. No certifica una reproducción.

El paper usa supervisión sintética de cuestionarios, aprendizaje de respuestas y
predicción final. Su evaluación PANDORA es **clasificación MBTI**; el apéndice
Big Five usa BFI-44 sobre Essays y también clasificación, con Macro-F1. No es
regresión de puntuaciones continuas en nuestro corpus. No convertir una mejora
relativa de F1 en puntos de RMSE ni utilizarla como criterio de aceptación.
[Fuente: secciones 2 y apéndice F](https://arxiv.org/html/2512.08814v2).

## Qué hace realmente el código oficial

Los enlaces fijan revisión y líneas; los hallazgos proceden de lectura estática,
no de ejecutar las pruebas de sus autores.

| Componente | Evidencia y consecuencia para nuestra adaptación |
| --- | --- |
| Ask | [`generate.py`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/roleplay/generate.py#L40-L101) y [`build_prompt`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/roleplay/mbti_questionnaire.py#L9-L32): GPT-4o, cinco temperaturas 0,2…0,6, posts y tipo MBTI como pista, 60 respuestas en −3…3. Genera para train y validación; excluye test. No copiar su interfaz con `true_type` a un generador que deba ser libre de etiquetas. |
| Particiones | [`load_splits`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/common.py#L57-L82): 60/20/20 y validaciones de disjunción; no nested CV. Mantener nuestros folds/máscaras y construir contextos internos propios. |
| Representación | [`export_embeddings.py`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/data/export_embeddings.py) extrae BERT CLS. [`load_user_embeddings`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/common.py#L151-L182) promedia posts. El MoE recibe un vector por autor, no atención nueva sobre todos sus posts. Reutilizaremos nuestros vectores congelados. |
| Answer | [`AnswerPretrainDataset`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/train_answer_pretrain.py#L20-L49) concatena autor + embedding de pregunta + one-hot del constructo. Predice respuesta escalar y usa media de generaciones. El checkpoint se elige con respuestas sintéticas de validación, generadas con su tipo. Eso no es compatible con generar respuestas usando nuestras etiquetas externas. |
| MoE | [`model_moe.py`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/model_moe.py#L5-L45): router softmax y suma de **todos** los expertos. No implementa top-k. El plan anterior proponía top-2; se corrige a mezcla densa. |
| Capacidad | [`train_answer_pretrain.py`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/train_answer_pretrain.py#L12-L17): 32 expertos, anchura 1024, 120 épocas. Son defaults originales, no un presupuesto razonado para nuestros 1288 autores. Adaptación pequeña explícita, no reproducción exacta. |
| Priors | [`compute_priors`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/common.py#L133-L148) filtra train: fiabilidad desde varianza entre generaciones e importancia desde separación de clases MBTI. Detect los recalcula y evita cargar priors antiguos sin control. Nuestro objetivo continuo necesita otra importancia o pesos uniformes. |
| Detect | [`DetectModel`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/train_detect.py#L41-L129): predice respuestas con MoE, aplica priors, fusiona por constructo con tronco del autor y usa cuatro cabezas MBTI. Sustituir por cinco salidas continuas y máscaras originales. |
| Objetivo | [`joint_loss`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/train_detect.py#L189-L191): SmoothL1 de respuestas + 0,05 × BCE. No trasladar BCE, umbral 0,5 ni esos coeficientes sin normalizar pérdidas. |
| Evaluación y persistencia | [`train_detect.py`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/scripts/train_detect.py#L194-L248) selecciona por Macro-F1 de validación y después evalúa test. Guarda pesos, no checkpoints completos de optimizador/RNG. Reutilizar nuestro motor/checkpoints y revisión externa diferida, sin ejecutar su lanzador. |
| Pruebas | [`test_paper_alignment.py`](https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/tests/test_paper_alignment.py) incluye controles de priors heldout, pérdidas y generación sin test. No demuestra el aislamiento nested de nuestra futura adaptación. |

Que Ask use etiquetas de su train es supervisión permitida en su planteamiento.
Que no use etiquetas test no basta para certificar nuestro protocolo: una etiqueta
externa usada para generar un objetivo auxiliar de checkpoint también influiría
indirectamente en selección. No se afirma que su estudio incumpla el protocolo
que declara; simplemente no es el que necesitamos aquí.

## Diseño de cuestionarios

| Inventario | Función en este estudio | Escala y tratamiento |
| --- | --- | --- |
| MBTI-60 de ROME | Control del contenido original; respuestas como features para predecir Big Five aprendiendo el mapeo solo en train. | −3…3. Usar sus 60 textos y asignación a cuatro constructos; no inventar correspondencia uno-a-uno con Big Five ni presentar promedios sin clave como puntuaciones psicométricas. |
| IPIP-50 | Control previamente previsto, cinco dominios. | 1…5 con anclajes oficiales de exactitud. Estabilidad emocional debe orientarse hacia neuroticismo al agregar. |
| BFI-2-60 | Alternativa Big Five prioritaria y cuestionario fijado para estudiar después el MoE. | 1…5 con anclajes de acuerdo, 60 ítems, cinco dominios y quince facetas. Reverse scoring `6-r` cuando indique la clave. Emocionalidad negativa se alinea con neuroticismo; no invertirla otra vez. |

BFI-2 tiene 12 ítems por dominio y cuatro por faceta. No es el cuestionario MBTI
de 60 preguntas del repositorio ni el BFI-44 del apéndice del paper. Descargar
formulario/clave oficiales durante la materialización, guardar fuente, hashes,
versión inglesa, IDs, constructo, faceta y signo; no copiar la clave de una versión
abreviada. Uso previsto: investigación académica no comercial según la
[información de los autores](https://www.ocf.berkeley.edu/~johnlab/bfi).
No se afirma que nuestras etiquetas procedan de ese inventario.

**Decisiones propias de este plan:** conservar abstenciones como ausentes, con
máscara. Agregado de dominio BFI-2 si hay ≥8/12 respuestas y de faceta si ≥3/4;
son umbrales de features de este estudio, no reglas normativas atribuidas al test.
Informar cobertura y sensibilidad descriptiva sin buscar otros umbrales con OOF.
No imputar valores faltantes como respuesta neutral observada. Los valores para
el predictor se imputan con la mediana del train y máscara; si una columna está
vacía en train, usar el centro teórico con indicador explícito de ausencia.

No tratar una conversión lineal de 1…5 a 0…100 como equivalencia con nuestras
etiquetas, que pueden tener otra escala de medida. El predictor aprende ese
mapeo dentro del train. No denominar respuestas inferidas «autoinformes reales».

## P09a: primero respuestas como features, sin arquitectura completa

**H9a:** el vector inferido aporta señal Big Five individual o condicional al
híbrido con coste menor que entrenar un MoE.

La entrada primaria del generador son los mismos posts C0 por autor, selección
R3-k32 congelada, máximo 2048 tokens de texto, sin nombres reales ni etiquetas.
Mismos posts, generador y presupuesto por autor para los tres inventarios;
registrar diferencias de longitud de ítems/coste. El generador usa los anclajes
de cada inventario, responde antes de reverse scoring y permite abstención con
soporte verificable. El resumen de seis evidencias de P08 no sustituye al texto
en este control: evita confundir la comparación con pérdida de información de
un resumen. Estructura/prompt en [PROMPTS.md](autonomy/research/PROMPTS.md).

Experimentos fijos, sin producto cartesiano de variantes adicionales:

- Q0: híbrido P08 y control solo cobertura/volumen de texto/respuestas.
- Q1-M: MBTI-60, respuestas crudas + máscaras + cobertura (una representación).
- Q1-I: IPIP-50, respuestas crudas o respuestas + dominios/coverage (dos).
- Q1-B: BFI-2-60, respuestas crudas o respuestas + cinco dominios + quince
  facetas y sus coberturas (dos). Máscaras siempre presentes.
- Cada representación con Ridge (siete alphas históricos) y CatBoost (cuatro
  ajustes históricos). **55 configuraciones de predictor**, no 55 ganadores.
- Control de igual información Q1-B+U: concatenar a las dos representaciones
  BFI-2 la misma media LUAR que recibirá el modelo neuronal; otros 22 ajustes,
  **77 configuraciones en total**. Estandarización solo con train. No atribuir al
  MoE una ganancia causada simplemente por añadir el vector semántico del autor.
- Cada familia individual, añadida al híbrido y retirada con reajuste interno de
  fusión. Control Q0 separa cobertura de orientación de las respuestas.

Inventario, representación, predictor, regularización y peso en ensemble se
seleccionan dentro de cada train externo, con cross-fitting de todo el stack.
No elegir «BFI-2 gana» desde el ranking externo y reutilizar el score como si
fuera evaluación independiente de esa decisión.

**Aceptación:** JSON/IDs/escalas y scoring correctos; soporte de toda respuesta no
nula; calidad de soporte ≥90 % en auditoría doble de 200 pares autor-ítem train
por hash (muestreo balanceado entre inventarios); mínimo de cobertura no sirve
para eliminar autores. Comparación individual/complementaria completa y recibos
válidos aunque no haya mejora. El resultado comparativo empírico sigue pendiente;
no se ha medido ninguna métrica nueva.

**Fin y dependencia:** sellar predicciones externas sin liberar sus scores,
publicar solo selección interna, coste y gates, y terminar el contrato P09a.
Solo después implementar Q2/Q3. No exigir victoria individual de Q1 para hacerlo;
un resultado negativo con complementariedad o una comparación válida de la
hipótesis arquitectónica sigue siendo informativo. Si falta calidad de extracción
o presupuesto, detener la rama, sin ocultarla como completada.

## P09b: destilación y MoE condicionado por preguntas

**H9b:** aprender respuestas desde embeddings reduce el coste de inferencia del
LLM y la tarea auxiliar mejora el predictor; la mezcla de expertos puede aportar
más que una red condicionada de capacidad pequeña.

BFI-2-60 se fija **antes de ver resultados** para esta comparación arquitectónica
por su correspondencia de constructos. Mantener los tres inventarios de P09a
como alternativas del selector final. No descartar cuestionarios por RMSE aislado.
La limitación del MoE a BFI-2 es de alcance/coste y queda explícita, no se toma
tras observar cuál gana en OOF.

Q2: red de respuesta condicionada, un experto. Q3: mezcla densa de 2 o 4 expertos,
router softmax, anchura 16. Nada de top-2, que no está en la implementación
oficial. Entrada por par: media LUAR existente (512), embedding MPNet de ítem
(768) y one-hot de dominio BFI-2 (5). Concatenación admite dimensiones diferentes;
no regenerar posts ni reducir dimensiones globalmente. Codificar solo los textos
de ítems nuevos, hasta 170 entre los tres inventarios, reutilizando los 50 IPIP
si son idénticos y compatibles. No emplear un embedding del autor ajustado con
sus propias etiquetas para producir una fila de calibración.

Preentrenamiento Answer sobre respuestas sintéticas del train del fit, máscara
por ítem y pérdida SmoothL1 sobre respuestas normalizadas a −1…1. Detect mantiene
la red Answer entrenable, tronco de autor y fusión por dominio, con cinco cabezas
continuas. Cada cabeza recibe los 12 ítems de su dominio y sus indicadores; no
aplanar respuestas ausentes a ceros observados. No BCE, clasificación ni binning
artificial de las etiquetas Big Five.

Objetivo propuesto:

`L = L_BigFive_masked + lambda_q * L_items_masked`

`L_BigFive_masked` conserva la pérdida existente: MSE por autor sobre sus rasgos
observados, escalada por 100² y promediada entre autores. `L_items_masked` es
SmoothL1 de respuestas en −1…1, primero media de ítems observados por autor y
luego entre autores con alguna respuesta. Un autor sin respuesta auxiliar puede
seguir contribuyendo a Big Five; uno sin texto usa el prior del train. No contar
60 filas de un autor como 60 autores independientes.

Q2: λ ∈ {0.1,1} × dos ajustes AdamW = cuatro candidatos.
Q3: expertos ∈ {2,4} × λ ∈ {0.1,1} × dos ajustes AdamW = ocho.
Anchura 16, dropout 0,2, máximo 25 épocas y paciencia 5 en cada etapa; reportar
las épocas de Answer y Detect por separado. Early stopping para ambas etapas
usa solo el subconjunto reservado dentro del train interno; refit de ambas
con épocas seleccionadas. La réplica no vuelve a elegir configuración/épocas.

Pesos de ítems **uniformes** en la comparación principal: una sola generación
greedy no permite estimar fiabilidad por varianza. No presentar varianza cero
como evidencia de fiabilidad perfecta. Para estudiar importancia en regresión,
control Q3-P: `abs(Pearson(respuesta_i, y_dominio))` solo entre autores train con
ambas observaciones, mínimo 20; constante/insuficiente ⇒ importancia cero;
normalizar dentro del dominio y fallback uniforme si todas son cero. Dos pesos
prefijados (uniforme/Q3-P) se comparan como regla dentro de meta-CV; ningún prior
usa etiquetas del heldout. No binarizar y para copiar la separación MBTI.
Fiabilidad entre generaciones queda fuera de esta versión: necesitaría muestreo
estocástico y presupuesto nuevo.

Ablaciones fijas: tronco sin cuestionario, respuestas directas Q1-B/Q1-B+U, red Q2,
MoE Q3, Q3 sin auxiliar (λ=0 como control, no búsqueda), y Q3-P. Separar ganancia
por supervisión, arquitectura y gating. Igualar embeddings, autores, texto y
splits; informar parámetros/tiempo, sin atribuir especialización psicológica a
los expertos solo por su activación.

Cota del conjunto neuronal: Q2 cuatro, Q3 ocho, Q3-P ocho, Q3 sin auxiliar
cuatro (dos números de expertos × dos ajustes AdamW), tronco sin cuestionario
dos: **26 configuraciones**, además de los controles Q1 ya calculados. Los pesos uniformes
frente a importancia participan en ajuste/selección local; no cambiar priors
después de entrenar y atribuirle el resultado de un modelo distinto.

**Aceptación/fin:** pruebas de máscaras/gradientes/scoring/aislamiento de priors y
profesor, cinco folds intactos, épocas/candidatos locales, contrastes individuales
y con ensemble. Sin dependencia del LLM en inferencia de Q2/Q3: usa posts y
preguntas, mientras Q1 requiere respuestas generadas para cada nuevo autor.
Conservar negativos y comparación de coste. Implementación y ejecución autorizadas tras la comparación Q1 aceptada, bajo el supervisor existente y los presupuestos acumulados.

## Aislamiento de generación, entrenamiento y evaluación

Protocolo principal de P09a/P09b: **el generador no acepta ninguna etiqueta Big
Five ni MBTI, siquiera de train**, ni predicciones del ensemble como sustituto.
Su API recibe posts, ítems, anclajes, instrucciones y IDs opacos. Así, la respuesta
es una representación fija de texto permitida para autores train, incluidos los
que actúen como validación en algún fold, sin circularidad desde objetivos.
Generar textos de un heldout no equivale a usar sus etiquetas: no existe ajuste
sobre su distribución ni actualización del generador. Test solo se transforma al
exportar en P10, sin etiquetas, con la misma configuración congelada.

Para cada outer fold o, sea F su train y V su validación:

1. Aislar el acceso a `y[V]` del entrenamiento. Guardar respuestas label-free con
   firma de texto, cuestionario/modelo/prompt; nunca firma dependiente de y.
2. Para cada train interno f⊂F: ajustar imputación, escalado, selección, modelo,
   priors y pesos usando f. Los targets auxiliares utilizados por Answer/Detect
   pertenecen solo a autores de f; early stopping es un subconjunto separado
   dentro de ese entrenamiento, nunca la validación interna usada para calibrar.
3. Meta-validación usa la predicción del procedimiento completo entrenado sin
   sus autores. Repetir selección upstream en ese contexto; no reusar modelos
   que vieron sus etiquetas ni OOF externo global como diseño meta.
4. Elegir procedimiento con calibración interna de F; refit con F; predecir V.
   Guardar sin abrir scores hasta P10. Ningún error de V corrige prompts/ítems.
5. Al refit final, misma selección interna sobre todo train; test sin etiquetas.

El profesor condicionado en etiquetas del método original se mantiene solo como
referencia metodológica y **se retira de los experimentos de esta versión**.
Cualquier estudio posterior suyo requerirá otro contrato y generación subordinada
a cada fit. Sus respuestas jamás se podrán mezclar como features directas con
respuestas label-free: habría circularidad y diferencia de información train/test.
Esto sustituye el Q4 opcional del plan anterior; no se ejecutó ni se borró ningún
resultado de Q4.

Gates del supervisor, deterministas y anteriores a aceptación:

- Mutar etiquetas externas y etiquetas auxiliares excluidas en sintético deja
  respuestas, imputación/escalado de train, priors, épocas, selección, pesos y
  predicciones idénticos. No abrir etiquetas test reales para probarlo.
- El acceso a objetivos externos/test se representa por un lector sintético que
  falla ante cualquier lectura desde el generador o código de fit. Comprobar
  también prompts/metadata y la ausencia de `true_type`/hint de etiquetas.
- Cambiar respuestas/textos heldout no altera parámetros aprendidos de train;
  puede alterar su propia feature y predicción.
- Usuario completo en un único split antes de expandir preguntas; máscaras de
  respuestas distintas de máscaras Big Five; ceros válidos preservados.
- Corrección de reverse scoring, Emotionalidad Negativa sin doble inversión,
  ausencia por ítem/dominio, autor vacío y priors degenerados.
- Compatibilidad completa de cachés/checkpoints; generación determinista no se
  recalcula por cambiar el fold; ajustes entrenables sí se rehacen donde corresponda.

## Ejecución por contratos y presupuesto

Se conserva el supervisor existente y su código. Para respetar «comparar antes
de implementar», se materializarán **dos contratos finitos**, no dos supervisores
nuevos ni un agente que escriba código durante una ejecución firmada:

1. Contrato A: P00…P08 + P09a. Requiere implementar solo estos métodos. Cierra
   con recibo/comparación interna P09a y predicciones externas selladas, sin P10.
2. Después: implementar Q2/Q3 conforme a este diseño, sin modificar fuentes
   firmadas previas ni consultar scores externos. Contrato B: verificar recibos
   y fuentes de A, ejecutar P09b y finalmente P10. Los módulos científicos nuevos
   se firman al iniciar B; nunca se editan contratos en marcha.

No adaptar el alcance de B por rankings externos. El paso a B requiere validez,
calidad y presupuesto de A, no mejora individual de RMSE. Si A termina pero B
no se materializa/ejecuta, el estudio global queda parcial aunque A figure
`complete` en su propio supervisor.

P09 conserva 20 CPU h, 24 GPU h, 36 wall h y 8 GiB: reservar a P09a hasta
12 CPU/16 GPU/24 wall/5 GiB y a P09b 8 CPU/8 GPU/12 wall/3 GiB; las cotas
incluyen imputación, búsquedas internas, verificaciones y reintentos. Generación
P09: hasta **16 M tokens entrada y 4 M salida** para tres inventarios, reintentos
y export final incluidos; sustituye los anteriores 8/2 M. Piloto técnico de 32
autores train por hash antes de la extracción completa, sin mirar etiquetas.
Si la extrapolación no cabe, bloquear/proponer otro contrato, no quitar folds.

El presupuesto global queda en 160 CPU h, 60 GPU h, 200 wall h de trabajo,
60 GiB y 28 días desde **el primer contrato**; tokens P08+P09: 24 M entrada y
6 M salida, API 0 €. B descuenta todo lo consumido en A, incluido tiempo apagado,
Codex y reintentos; crear otro run no reinicia las cotas. Doce tareas de fase
por el desdoblamiento P09: 48 revisiones máximas con dos intentos y dos revisiones
por intento, dentro de 64. El supervisor actual aplica límites por run; el gate
inicial de B debe comprobar el saldo global y fijar sus límites restantes.

Quedan pendientes la materialización de ítems/claves, backend y verificadores,
comparación real Q1 y toda implementación Q2/Q3. No se han calculado RMSE nuevos,
ni inferido respuestas ni activado el plan. La comparación empírica se hará bajo
este protocolo, no se sustituye por las cifras publicadas.
