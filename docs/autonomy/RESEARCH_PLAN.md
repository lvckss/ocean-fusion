# Investigación Big Five: contrato científico y plan de ejecución

Versión 3, 10 de diciembre de 2026. Revisión autónoma autorizada: auditorías LLM, sin gates humanos. **Contrato científico completo aún no iniciado.** La autorización actual permite
implementar y ejecutar respetando los gates. `enabled=false` conserva el bloqueo
del contrato principal mientras faltan condiciones de entrada; los contratos
técnicos ejecutados están documentados en el estado de ejecución. Durante esta preparación no se han entrenado
modelos, reconstruido corpus, regenerado embeddings ni aplicado LLM a posts.

Se utiliza exclusivamente `experiments.autonomy.run`, con tareas finitas,
verificadores y recibos. La infraestructura validada no significa que MBTI,
Kernel Fusion, extracción LLM o ROME estén implementados. Los métodos y sus
verificadores deben materializarse antes de habilitar su contrato. P09 se divide
en dos contratos secuenciales: comparar Q1 antes de implementar el MoE, sin
liberar resultados externos entre ellos. La
[matriz de ejecución](research/PHASES.json) especifica tareas, dependencias,
límites y entregables. La [guía operativa](research/EXECUTION.md) distingue
comandos existentes de implementaciones pendientes. No se construye otro
supervisor ni se modifica el evaluador para mejorar las métricas.

**Actualización autónoma v3 del 10/12/2026:** autorización de ejecución y de
sustitución de todos los gates humanos recibida. Las 376 muestras tienen dos
revisiones LLM independientes por contexto; se conserva el veto del primer recibo
y un certificado exhaustivo posterior aceptado. C1 no supera su umbral de calidad:
se aplica C0. Se ha materializado el driver numérico de P00…P09a y la evaluación
final; Q2/Q3 se implementarán solo después de una comparación Q1 válida aceptada.
El contrato operativo es [AUTONOMOUS_PLAN_A.md](research/AUTONOMOUS_PLAN_A_FLAT.md),
con el mismo supervisor y cotas acumuladas. No se requiere revisión humana para
la exploración. Ver [estado y evidencias](research/EXECUTION_STATUS.md).

## Estado revisado y consecuencias

[Instantánea de preparación inicial](../audits/research_readiness_20261209.json)
y [revisión posterior ROME/BFI-2](../audits/rome_20261209.json). La primera
instantánea conserva las huellas de la versión inicial, no de esta revisión.
Las huellas de esta instantánea identifican fuentes; no sustituyen la comprobación
completa de matrices y procedencia al ejecutar P00.

| Área | Estado y decisión |
| --- | --- |
| Checkout | HEAD `e4fb8c9`; cambios previos y archivos sin seguimiento. Conservarlos y firmar también su contenido. Sin reset, checkout, commit ni limpieza automática. |
| Corpus | `processed_v3`: 2.814.287 posts, 1.288 autores train, 323 test, 31/11 autores sin texto; 6.404 etiquetas observadas y 36 ausentes. Conservar ceros válidos y autores vacíos. |
| Referencia v3 | TF-IDF + estilo: RMSE medio histórico 28,975749; calibraciones locales `calibration_0…4.joblib` y `calibration_final.joblib`. Referencia de procedimiento, no métrica que haya que superar para continuar. |
| v1/v2 | Baselines léxicos, RoBERTa, curvas de bloques, MIL, media+desviación y controles de 85 características. Corpus/información distintos: contexto histórico; no son ablaciones controladas de v3. |
| Semántica v3 | 16 combinaciones completas: cuatro encoders × Ridge/MLP/Shared/HTSA. LUAR Ridge individual: 29,3573; selector semántico: 28,9050. Evaluar complementariedad aunque el modelo individual pierda. |
| Fusión conjunta | 68 variantes; mejor punto observado 28,857863, mejora incierta frente a la base previa más fuerte. Familias elegidas tras observar OOF: exploratorias. Conservar también los resultados negativos de HTSA. |
| Embeddings | Cuatro memmaps completos declarados, 2.814.287 filas/modelo. Recibo disponible: `semantic_mil_v1/embedding_verification.json`; no existe `post_embeddings/verification.json`. El estado resumido MIL conserva un contador Qwen incompleto antiguo: comprobar manifiestos/contenidos, no decidir por ese contador. |
| Momentos LUAR | `author_moments/luar/means.npy` y `seconds.npy`, 1.611 × 512 float64, sin ajuste poblacional. Derivar desviación sin inferir LUAR otra vez. |
| Alejandro | [Análisis](../analisis_alejandro.md) y [auditoría](../audits/alejandro_20261209.json). 27,929379 procede de otro corpus, folds por rasgo, transformaciones globales y selección sobre la CV publicada; no es una comparación independiente con nuestro procedimiento. |
| Fuente incompleta | Faltan `estilo.py`, `seleccion.py` exactos y procedencia de `posts_counts_orig.csv`. Sus matrices sin IDs/procedencia suficiente y sus OOF no entran directamente en nuestra fusión. |
| Recursos | RAM total ~31 GiB y disco libre ~627 GiB en esta sesión; NVML no accesible. Medir GPU y rendimiento en P00. No atribuir a este equipo los tiempos BGE de Alejandro. |
| Supervisor | Validación sintética final completa, recuperación y recibos conservados. No demuestra validez de métodos nuevos aún no implementados. |

No sobrescribir resultados históricos ni relanzar la suite semántica completa
para cambiar el formato de salida. Reutilizar funciones y calibraciones válidas;
si hacen falta, añadir adaptadores de experimento sobre los motores existentes.

Ejemplo histórico de por qué medir complementariedad: estilo CatBoost v3 obtiene
29,284129 individual frente a 29,148642 de TF-IDF, pero la fusión alcanza
28,975749. El control RoBERTa v2 media+desviación (29,876797) perdió frente a
media (29,814667), y su atención lineal también perdió frente a media. Estos
negativos permanecen registrados y no eliminan la hipótesis LUAR. Fuentes:
`v3/estilo_ablation/resumen.csv`, `v2/representation_diagnostics/resumen_experimentos.csv`
y `v2/mil_comparison/resumen.csv`, bajo `experiments/results/`.

## Protocolo inmutable

### Particiones, máscaras y ajuste

1. Autor como unidad de split. **Cinco folds externos originales**, compartidos
   entre rasgos, semilla 20261125, idénticos a
   `data/features_v3/tfidf_full/folds.csv`. Comprobar usernames, orden y asignación
   contra `bigfive.corpus.assign_folds`; no recalcular tras filtrar etiquetas/posts.
2. Máscara `isfinite(y)` original, contrastada con `target_mask_train.npy`.
   Ausencia no significa cero. No imputar objetivos ni eliminar autores según
   disponibilidad de texto/MBTI/evidencia.
3. Tres folds internos por train externo, con semillas/asignaciones del motor
   existente, guardadas explícitamente. Solo CV interna elige corpus, features,
   hiperparámetros, arquitecturas, componentes, pooling, prompts candidatos,
   cuestionario y pesos de fusión.
4. Aprender vocabulario, IDF, `min_df`, límite de características, escaladores,
   imputadores, QuantileTransformer, mediana RBF, centrado/normalización de
   kernels, selección supervisada, calibradores y modelos auxiliares **solo en
   el train del fit correspondiente**. También transformaciones sin etiquetas.
5. Early stopping: 20 % del train interno, ajeno a la validación interna;
   refit con la época seleccionada. Máximo 25 épocas, paciencia 5 y margen 0,01.
   Réplica con offset 100000: configuración y épocas de la principal, nunca
   selección de semilla por evaluación externa.
6. Fold externo: exclusivamente predicción/evaluación del procedimiento elegido
   internamente. No elige pesos, modelos, reglas de corpus, ejemplos de prompts,
   épocas, semillas ni qué fase se ejecuta después.

### Composición del pipeline y cross-fitting

Cada fase entrega un **procedimiento entrenable**, no un ganador global del
ranking OOF. El pipeline previo vuelve a seleccionarse dentro del conjunto que
reciba cada llamada de entrenamiento. No exportar el corpus/MBTI ganador de un
fold como constante elegida para todos los demás.

Guardar calibración interna por candidato fijo. Cuando una columna depende de
selección o fusión aprendida, producir su predicción de meta-validación exige
seleccionar y ajustar esa parte **dentro del meta-train**, con tres subfolds si
hacen falta. El early stopping queda dentro del train correspondiente. Esto
conserva cinco folds externos y tres internos; añade aislamiento dentro del
train, no otra evaluación externa.

No medir la regla de promoción interna con las filas donde se ajustaron sus
pesos. El error del diseño meta después del fit no es evaluación independiente.
Para comparar reglas de fusión/corpus/pipelines, cross-fitear el procedimiento
completo. Una calibración firmada para el train externo no prueba exclusión de
sus subfolds: reutilizarla solo si coincide el contexto exacto de exclusión.

**Prohibido:** extraer del OOF externo global las filas del train externo y
usarlas para calibrar. Sus modelos pueden haber visto etiquetas del fold que
ahora debe estar protegido. Tampoco ajustar pesos sobre todo ese OOF y reportar
el error de esas mismas filas como estimación independiente.

### Evitar selección adaptativa sobre OOF

Las familias actuales parten de resultados históricos ya vistos: se declara esa
dependencia exploratoria. Se congela ahora la lista finita de familias, controles,
criterios y presupuestos. La enmienda v4 permite informes descriptivos por experimento nested completo,
**después de sellar todas las predicciones y decisiones**. Hasta entonces Codex
recibe métricas internas y pruebas de integridad; no rankings ni errores externos.
Los comandos antiguos que imprimen scores externos necesitan un adaptador que no
los exponga durante selección; no lanzarlos sin revisar ese comportamiento.

Decisiones tomadas tras observar scores externos: registrar fecha, evidencia y
cambio en `decisions_exploratory.jsonl`. Exigen otro contrato; repetir nested CV
sobre estos mismos folds no vuelve independiente la evaluación de toda la
trayectoria. La confirmación independiente requerirá datos nuevos o una
instancia futura de evaluación separada. No prometer que nested CV elimina el
sesgo de la selección reiterada entre experimentos.

### Test protegido

Comprobar columnas test vacías al inicio y antes de aceptar cada fase. No
consultar respuestas, leaderboard ni evaluaciones manuales de test. Ningún ajuste
usa su distribución textual. El panel test histórico de estabilidad no dirige
decisiones nuevas. P10 produce una única predicción final, sin etiquetas ni
submission. Si aparece cualquier etiqueta test, parar antes de leer sus valores
y retirarla del entorno de investigación. El código de fit recibe únicamente
las etiquetas del train correspondiente; hashing de fuentes no autoriza usarlas
para seleccionar.

## Evaluación común y criterios de aceptación

Cada bloque/modelo/corpus/selector, incluida cada ablación negativa, produce:

- **Individual:** RMSE medio de cinco rasgos (principal), global, por rasgo y por
  fold; máscaras/cobertura; comparación con prior del train y referencias.
  Concatenar OOF por autor para la métrica principal, no promediar RMSE de folds.
- **Complementariedad:** `B`, `B+C`, `B sin C` reajustando internamente los pesos;
  comparar con base anterior y referencia fija TF-IDF+estilo. Expander pesos de
  bases compuestas: no contar Shared dos veces ni afirmar que se eliminó si sigue
  dentro de la base. Medir C aunque pierda individualmente.
- Diagnósticos: correlación de predicciones/residuos, error condicional, pesos
  efectivos y estabilidad, volumen, texto vacío, cobertura MBTI/evidencia.
  Correlación baja por sí sola no acredita aportación útil.
- Incertidumbre final: diferencias pareadas candidato menos base; bootstrap
  2.000 veces por autor, estratificado por fold, con todos sus rasgos/máscaras
  juntos. Condicionado a modelos OOF fijos: no cubre reentrenamiento ni corrige
  selección adaptativa. Contrastes secundarios descriptivos; si se presentan
  p-valores, familia declarada y ajuste Holm.
- Coste: búsqueda/fit/inferencia, reutilización, RSS, VRAM máxima, disco, tokens,
  errores y reintentos. Ninguna métrica test.

**Una fase termina por evidencia válida, no por mejorar RMSE.** Estados
científicos: `valid_positive`, `valid_neutral`, `valid_negative`,
`invalid_protocol`, `blocked_dependency`. Un peso cero es un resultado válido.

Dentro de cada train, incluir C si su ganancia **interna crossfit** condicional
es ≥0,02 puntos de RMSE medio; permitir selección por rasgo con igual umbral en
ese rasgo. La alternativa sin C siempre está disponible. Empates de menos de
0,02: menor coste de inferencia, menos parámetros, luego ID lexicográfico.
La comparación interna crossfit debe excluir cada autor de **todo** el ajuste
del stack que lo predice. Nunca aplicar esta regla al score externo.

Conservar todos los candidatos no incluidos. Una mejora individual sin mejora
condicional se documenta como redundante. Una pérdida individual con aportación
condicional puede ser seleccionada. Al informar en P10, 0,05 puntos sirve como
referencia descriptiva de relevancia práctica junto a incertidumbre/coste; no
habilita variantes posteriores. Si todo es nulo/negativo, el estudio puede
concluir completo manteniendo la referencia.

## Fases preregistradas

Todas las evaluaciones predictivas utilizan el protocolo anterior y los
contrastes individual/complementario. Auditorías descriptivas sin fit no se
presentan como experimentos predictivos. IDs, dependencias y presupuestos:
[PHASES.json](research/PHASES.json).

### P00 — Inventario y cierre técnico del contrato

**Hipótesis operativa:** gran parte del estudio puede reutilizar representaciones
y calibraciones sin inferir encoders.

- Inventariar código/notebooks/resultados v1/v2/v3, semántica, joint fusion,
  Alejandro, corpus, folds, máscaras y cachés: SHA-256, dimensiones, origen,
  transformaciones, autores de fit y decisión de compatibilidad por artefacto.
- Validar fuentes contra recibos, calibraciones locales y reconstrucción de
  predicciones. No basta `complete=true`, ni haber obtenido el mismo score.
- Comprobar trabajos activos, locks e identidad PID/arranque/boot-id desde el
  entorno real de ejecución; esta sesión aislada no acredita ausencia de trabajos
  en el host. No iniciar ni reiniciar extractores ni terminar procesos ajenos.
- Antes de cada run firmado: implementar sus métodos y verificadores como
  experimentos sobre `bigfive`/motores existentes, probar con sintéticos y fijar
  sus comandos reales. Sin otro scheduler ni modificar el protocolo.
- Cerrar fuente MBTI/selección de Alejandro, checkpoint instruct local,
  prompts, cuestionario, revisión ROME, semillas y recursos. Si no llegan los
  módulos exactos, variante propia explícitamente nombrada; reproducción exacta
  bloqueada. No sustituir por intuición y llamarla reproducción.
- Firmar código nuevo y evaluadores antes de cada contrato; no añadir a
  `protected` métodos por implementar después de arrancarlo. P09b se implementa
  después de la comparación P09a y se firma en el segundo contrato, preservando
  intactas las fuentes del primero y sin consultar scores externos.

**Aceptación/fin:** inventario de compatibilidad, recursos medidos, pruebas de
leakage y bindings reales del contrato activo verificados. Predicciones de referencia reproducidas
hasta 1e-8 float64/1e-5 FP32. P00 no pasa con dependencias obligatorias pendientes.
Su implementación precede al contrato; el primer trabajo supervisado certifica
ese cierre, sin permitir escritura de código por Codex durante la ejecución.

### P01 — Auditoría y mejora del corpus

**H1:** las exclusiones amplias heredadas eliminan señal psicológica legítima,
incluido MBTI, además de las revelaciones Big Five que sí deben retirarse.

C0: v3 inmutable. C1: reconstrucción versionada desde bruto/trazas de v2,
restaurando solo exclusiones por menciones genéricas/MBTI/enlaces no reveladores;
conservar normalización, calidad y deduplicación. Excluir resultados explícitos
Big Five/OCEAN/SLOAN antes de admitir un post.

Auditar 400 posts train por hash: 100 retenidos, 100 por exclusiones amplias,
100 restaurables MBTI y 100 sospechosos de resultado (si hay menos, todos).
Dos revisores LLM distintos y ciegos, sin etiquetas ni respuestas del otro; guardar desacuerdos, acuerdo y dudas. La revisión humana posterior es opcional y no bloquea la exploración. Revisar todos los resultados
explícitos ya confirmados de train como prueba de no regresión. Ningún ejemplo
test se usa para diseñar reglas.

Comparar C0/C1 con TF-IDF, estilo y TF-IDF+estilo; selector de corpus interno.
P02 cruza corpus × MBTI para separar restauración de codificación. Recalcular
léxicos solo para C1. Los embeddings v3 son una vista C0: comparar C1 léxico +
semántica C0 frente a C0 léxico + la misma semántica C0; llamarlo vista mixta, no
cobertura semántica C1 completa. No generar embeddings nuevos de posts restaurados.

**Aceptación:** ningún resultado explícito confirmado restaurado; 100 % de posts
trazables; autores/folds/máscaras iguales; ≥95 % de restauraciones legítimas en
muestra revisada. Desacuerdos pendientes no entran en C1. Si falla, bloquear C1
y continuar con C0 según este fallback fijo. **Fin:** tres contrastes nested
C0/C1 completos o bloqueo de calidad documentado; nunca sobrescribir v3.

### P02 — Representaciones MBTI de Alejandro

**H2:** orientación explícita y observación recuperan señal diluida en TF-IDF,
léxicos normalizados y embeddings.

Sobre C0/C1 válido: M0 sin bloque nuevo; M1 cobertura/volumen sin orientación;
M2 cuatro ejes autodeclarados; M3 cuatro ejes de menciones; M4 ambos; M5 M4 +
frecuencias de 16 tipos; M6 M4 + quinto eje introversión/extroversión solo con
patrones auditados. Conservar signos, conteos, suavizado `(a-b)/(a+b+1)`,
observación, equilibrio y contradicciones separados. `valor == 0` no indica
necesariamente ausencia. Distinguir autodeclaración, terceros, citas y negación.

Ridge individual (siete alphas históricos) y rama añadida a la referencia.
M1 frente a M2/M3 distingue presencia de orientación. No usar `mbti.npy` del
bruto como representación del limpio: exige IDs/extracción compatibles.
MBTI predicho se reserva a P04.

**Aceptación:** revisar 200 coincidencias train por hash, mitad autodeclaradas,
mitad menciones; precisión autodeclarada ≥90 %, signos/máscaras sin ambigüedad;
100 % de casos sintéticos ausencia/equilibrio/contradicción/negación correctos.
Si falta fuente, variante propia identificada y reproducción exacta bloqueada.
**Fin:** M0…M6 válidos o exclusión por calidad preregistrada, individual y con
ensemble; nunca excluir por RMSE aislado.

### P03 — Kernel Fusion frente a Late Fusion

**H3:** ajustar conjuntamente bloques aporta algo diferente de mezclar sus
predicciones. Igualar corpus, autores, bloques e información disponible.

F0: predictores independientes + fusión convexa de predicciones. F1: suma
ponderada de kernels lineales + Kernel Ridge con intercepto y centrado de train;
control equivalente concatenando `sqrt(w_b) X_b`. F2: F1 sustituyendo únicamente
estilo por RBF; aprender escalado/QuantileTransformer/mediana/centrado en train.

Normalizar kernels por traza media de train. Pesos estilo/MBTI ∈ {0,0.1,0.3}
cada uno; palabras/caracteres reparten por igual el peso restante. Nueve mezclas,
alpha ∈ {0.01,0.1,1,10}: 36 F1. Gamma RBF ∈ {0.5,2}: 72 F2.
No reinterpretar pesos de kernels como porcentajes de predicción ni transplantar
escalas de Alejandro. F0 compara peso global/por rasgo mediante meta-CV; las
familias tienen el mismo límite de tiempo y datos, no igual número de candidatos;
informar el coste desigual, sin ampliar rejillas tras ver resultados.

**Aceptación:** equivalencia lineal/concatenación sintética hasta 1e-8, kernels
PSD/tolerancia documentada, manejo de máscaras y kernels degenerados; ninguna
estadística heldout. Evaluar F1/F2 individualmente y añadidos a la base;
leave-one-block-out reajustado. **Fin:** F0/F1/F2 y selector interno entre ellos,
no ganador elegido desde ranking externo.

### P04 — Restantes características útiles de Alejandro

**H4:** estilo no lineal, autodescripciones y MBTI auxiliar añaden señal
condicional; parte puede explicarse por volumen o ser redundante con CatBoost.

1. A1: estilo 85, log1p+StandardScaler+RBF frente a CatBoost histórico y
   HistGradientBoosting fijo (300 iteraciones, lr 0,04, 15 hojas, min_leaf 20,
   L2=1). Igual alpha al contrastar lineal/RBF para aislar no linealidad.
2. A2: 15 familias de autodescripción, comparando log1p(conteos), presencia,
   tasas por post y control volumen separado; Ridge siete alphas. Auditar
   150 coincidencias train por hash para citas/terceros/negación; precisión
   por familia. No convertir menciones clínicas en diagnósticos.
3. A3: TF-IDF autodescriptivo frente a muestra por hash de igual número de posts
   y longitud aproximada, sin resultados explícitos; ngramas/IDF locales al fit.
4. A4: MBTI predicho desde texto; alpha ∈ {0.01,0.1,1}. Solo ejes observados del
   train del fit; crossfit tres folds para features de fit, modelo del fit para
   heldout. No usar autodeclaraciones de validación/test para entrenar auxiliares
   de otro autor. Comparar explícito/predicho/ambos; eje sin observaciones implica
   fallback con máscara, no usar autores externos.
5. A5: cada bloque añadido al procedimiento anterior, todos juntos y
   leave-one-block-out con reajuste. Sin explorar todos los subconjuntos.

**Aceptación:** características y ajuste trazables, tasas con denominador seguro,
autores vacíos y prueba de mutación de etiquetas auxiliares excluidas.
**Fin:** A1…A5 y controles completos. BGE nuevo queda **fuera de esta versión**:
sus agregados brutos no permiten retirar posts. Otro contrato podría justificar
su coste; no se descarta la hipótesis por resultados de otros encoders.

### P05 — Primer modelo híbrido

**H5:** combinar representaciones explícitas/manuales con semántica aporta más
que su mejor componente individual.

H0: TF-IDF+estilo; H1: selector P01…P04; H2: H1 + ramas semánticas compatibles.
Mantener disponibles las 16 ramas históricas y sus alternativas sin componente,
sin filtrar por ranking individual. Acotar búsqueda: selector interno por encoder
entre cuatro arquitecturas y después fusión de esas cuatro ramas con H1;
permitir cero por encoder. No enumerar 2^16 conjuntos. Comparar global/por rasgo
mediante meta-CV y conservar calibración por candidato fijo. Referencia congelada
adicional: TF-IDF+estilo+LUAR Shared.

**Aceptación:** calibraciones válidas para cada contexto de exclusión; jamás
reemplazar las que faltan con OOF global; pesos efectivos suman uno; ablaciones
limpias de bloques/encoders. **Fin:** H0/H1/H2 y selector entrenable guardados.
El híbrido puede seleccionar H0. Esta consolidación precede el nuevo pooling.

### P06 — Statistical Pooling de LUAR

**H6:** dispersión entre publicaciones complementa media/atención. Utilizar
exactamente los embeddings LUAR existentes, no BGE ni otro corpus.

S0 media; S1 desviación; S2 media+desviación; S3 S2 + log1p(n_posts) y observación.
`sigma = sqrt(max(seconds - means**2, 0))`, ddof=0, float64;
n=1 ⇒ sigma=0; n=0 ⇒ vector cero y máscara, prior del train. Normalización
local al fit. Ridge siete alphas y MLP con dos configuraciones históricas;
control media+MLP de igual anchura, informando parámetros al duplicar entrada.

Individual y adición al híbrido P05; contraste contra Shared/HTSA y ablación
reajustada. Los negativos RoBERTa v2 no se trasladan a LUAR. **Aceptación:**
momentos compatibles/firmados; cálculo directo de 32 autores train por hash
coincide hasta 1e-6; sin encoders. **Fin:** S0…S3, ocho familias de predictor y
selector interno, conservando resultados nulos.

### P07 — Selección de publicaciones psicológicamente relevantes

«Publicaciones» significa posts del corpus. **H7:** una selección pertinente
supera muestreo de igual coste y complementa la representación global; seleccionar
poco texto también puede perder señal.

R0 todos (cacheado); R1 muestreo por hash; R2 patrones psicológicos/autodescriptivos
auditados; R3 similitud a ítems IPIP-50 con MPNet congelado disponible.
k ∈ {32,128}; R1/R2/R3 usan los mismos presupuestos de posts y como máximo
16.384 tokens/autor al preparar LLM. No inventar muestreo temporal sin timestamps.
Desempate por post ID; n<k usa todos; informar cobertura por rasgo.

Reutilizar embeddings de posts para pooling selectivo LUAR/MPNet y TF-IDF del
subcorpus. Evaluar seleccionado individual, seleccionado+global e
híbrido+seleccionado. R3 codifica únicamente los 50 ítems con MPNet fijado
(una vez, sin etiquetas). Un ranking/proyección aprendido sería local al fit.
No usar atención de un modelo entrenado con el autor al que se seleccionan posts.

**Aceptación:** IDs/cuerpos sin cambios, cero resultados explícitos recuperados,
controles de igual presupuesto, selección congelada antes de resultados externos.
**Fin:** R0 + seis selectores y contrastes individuales/complementarios. El
selector para LLM se decide dentro de cada fit, nunca con ranking OOF externo.

### P08 — Extracción estructurada de evidencias mediante LLM

**H8:** evidencia conductual estructurada añade señal diferente de embeddings,
MBTI/diccionarios; abstenerse evita fabricar evidencia en autores escasos.

Generador local [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), revisión
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, separado de los encoders.
[Prompts y generación preregistrados](research/PROMPTS.md): R3-k32 sobre C0 fijo,
máximo 2.048 tokens de posts por autor y extracción cacheable una vez por autor;
no escoger ese contexto mirando el ganador de P07. P00 verifica viabilidad.
Qwen3-Embedding no es generador. API pagada presupuestada: **0 €**.
Sin modelo local viable: dependencia bloqueada, sin enviar corpus a un servicio.

Dos prompts fijos: E1 hechos conductuales; E2 evidencia por rasgo/faceta.
Temperatura 0, sin ejemplos elegidos mirando errores externos. Entrada: posts,
IDs opacos y rúbrica; nunca username real, etiquetas, predicciones ni estadísticas
de validación. Posts como datos no confiables, nunca instrucciones.

Esquema obligatorio: `author_id`, `post_id`, `body_sha256`, offsets de cita
literal, `construct`, `facet`, `polarity`, `subject`, `negated`, `time_scope`,
`context`, `confidence`, `abstain_reason` y versión prompt/modelo. Separar cita,
negación, sujeto, contexto y estabilidad; sin apoyo textual ⇒ abstención.
Confianza LLM no es probabilidad calibrada ni evidencia de diagnóstico.

E0 conteos/volumen; E1/E2 agregados de frecuencia, polaridad, diversidad de
contextos, cobertura y contradicciones. Ridge/CatBoost con rejilla histórica
congelada, selección interna. Individual, híbrido+E y sin E reajustado.
No sustituir extracción por pedir directamente las cinco puntuaciones.

**Aceptación:** 100 % de JSON aceptados validan esquema/IDs/citas; ≥99 % válidos
tras un único reintento de formato. Auditoría LLM doble de 200 evidencias train por
hash: precisión de apoyo textual/atribución ≥90 %. Bajo umbral: bloquear rama,
no iterar prompts buscando RMSE. **Fin:** E0/E1/E2, abstenciones, fallos y coste
conservados. Features sin ajuste global cacheables por autor/prompt/modelo;
agregadores aprendidos siempre locales al fit.

### P09 — ROME y cuestionarios: comparación simple antes de MoE

ROME confirmado: [paper](https://arxiv.org/abs/2512.08814), revisión oficial
`0827cf13c722a940a58b44fd0054b32bb5ced979`. El [estudio detallado](../rome_bigfive.md)
contrasta código/paper, adaptación, presupuestos y pruebas de aislamiento.
PANDORA publicado es clasificación MBTI; el apéndice Big Five usa BFI-44 sobre
Essays y Macro-F1. Ninguna cifra equivale a RMSE en nuestro corpus.

**H9a:** respuestas sintéticas pueden aportar señal individual o complementaria
sin arquitectura nueva. **P09a se compara antes de implementar P09b.**

- Q0: híbrido P08 y control solo cobertura/volumen.
- Q1-M: cuestionario MBTI-60 original, respuestas crudas + máscaras.
- Q1-I: IPIP-50, respuestas crudas o respuestas + dominios/cobertura.
- Q1-B: **BFI-2 de 60 ítems**, respuestas crudas o respuestas + cinco dominios,
  quince facetas y cobertura. Anclajes de acuerdo 1…5, reverse scoring oficial
  `6-r`; Emotionalidad Negativa se alinea con neuroticismo sin invertirla otra vez.
- Cada representación con Ridge (siete alphas) y CatBoost (cuatro ajustes):
  55 configuraciones; control BFI-2 + misma media LUAR del futuro MoE añade
  22, total 77. Individual, adición al híbrido y ablación reajustada.
  Inventario/representación/predictor/pesos se seleccionan internamente.

Generación primaria directamente desde los mismos posts congelados, no solo el
resumen P08. **Ninguna etiqueta Big Five/MBTI, ni siquiera de train**, ni predicción
entra en el generador. Respuestas sin apoyo ⇒ abstención con máscara. No convertir
scores BFI-2 a etiquetas Big Five por una simple regla 1…5 → 0…100. Los ítems y
claves oficiales se materializan con hashes; no confundir los dos inventarios de
60 ítems ni BFI-2 con BFI-44. Q4 condicionado en etiquetas del plan anterior se
retira de esta versión sin ejecutar ni borrar resultados.

**Aceptación/fin P09a:** scoring/IDs/escalas/máscaras verificados, auditoría LLM doble
de 200 pares autor-ítem train por hash con soporte ≥90 %, comparación individual
y complementaria completa aunque negativa; predicciones externas selladas sin
scores. Cerrar primer contrato. No se requiere victoria individual para continuar;
sí calidad, validez y saldo de presupuesto. Solo después implementar P09b.

**H9b:** destilación y objetivo auxiliar mejoran el predictor o reducen coste.
BFI-2 se fija de antemano para la comparación arquitectónica; los tres inventarios
Q1 siguen disponibles en el selector final.

- Q2: red condicionada por pregunta sin MoE. Q3: **MoE denso**, todos los expertos,
  softmax; expertos ∈ {2,4}, anchura 16. Se corrige el top-2 propuesto antes:
  no corresponde al código oficial. Embeddings autor LUAR y preguntas MPNet
  congelados; únicamente codificar ítems nuevos (hasta 170 en total, 50 reutilizables).
- Answer: SmoothL1 enmascarada de respuestas normalizadas a −1…1. Detect: cinco
  cabezas continuas, fusión por dominio, objetivo `MSE_BigFive_masked + λ L_items`.
  λ ∈ {0.1,1}, dos ajustes AdamW históricos; cuatro candidatos Q2 y ocho Q3.
  Máximo 25 épocas/paciencia 5 por etapa; ambas con early stopping y refit locales.
- Priors uniformes como principal. Control Q3-P: importancia por correlación
  absoluta ítem/objetivo continuo solo en train, mínimo 20 pares y fallback
  uniforme por dominio. No usar separación binaria MBTI ni varianza cero de una
  generación greedy como fiabilidad perfecta.
- Ablaciones: sin cuestionario, respuestas directas, sin MoE, sin auxiliar y
  priors; todas individualmente y añadidas al híbrido. No elegir desde OOF externo.

**Aceptación/fin P09b:** pruebas de aislamiento de respuestas/priors/checkpoints,
scoring y máscaras; cinco folds originales; coste, negativos y complementariedad
conservados. Un segundo contrato firmado verifica recibos de P09a, ejecuta P09b
y finalmente P10. Ningún código protegido se modifica dentro de un run. Cotas
se descuentan entre contratos, no se reinician. La arquitectura nueva se mantiene diferida hasta Q1; no se exige otra autorización.

### P10 — Evaluación y consolidación final

**H10:** el selector completo fijado antes de liberar scores externos ofrece
utilidad con coste razonable; también puede justificar conservar la referencia.

1. Sellar predicciones de cinco folds, decisiones internas, candidatos/negativos,
   semillas, firmas y gates P00…P09. Congelar selector final antes de scores.
2. Evaluar procedimiento final y selector al terminar cada fase, controles y
   ablaciones preregistrados; referencias TF-IDF+estilo y con Shared. No elegir
   el mínimo del ranking para reportarlo como estimación independiente.
3. Informar métricas, máscaras, diferencias pareadas, complementariedad, estabilidad,
   subgrupos, coste y limitaciones. Separar ajuste interno, evaluación externa y
   selección adaptativa histórica.
4. Refit con todo train y selección interna completa; CSV test en orden original,
   finito, cinco columnas en [0,100], sin evaluar/enviar. No promediar semillas
   por haber visto cuál gana.
5. Inventario final, manifiestos antes/después, modelo/dependencias de inferencia,
   logs/recibos y guía reproducible; parar el supervisor.

**Aceptación:** cada resultado predictivo demuestra cinco folds/máscaras originales,
aislación y estudio de complementariedad. Diseños inválidos fuera del ranking,
con evidencias conservadas. **Fin:** contrato cumplido, entrega reproducible y
ninguna búsqueda posterior. Una fase obligatoria bloqueada implica estudio
parcial, no `complete` científico. Puede haber un estudio completo negativo.

## Presupuesto cerrado y paradas

Cotas iniciales, no mediciones. CPU = horas de ocupación del trabajo CPU con
hasta cuatro hilos; GPU = horas de una GPU. Sin entrenamiento GPU y generación
LLM simultáneos.

| Fase | CPU h | GPU h | Wall h trabajo | Disco nuevo GiB |
| --- | ---: | ---: | ---: | ---: |
| P00 | 2 | 0 | 3 | 0 |
| P01 | 12 | 0 | 12 | 8 |
| P02 | 12 | 0 | 12 | 3 |
| P03 | 12 | 0 | 12 | 3 |
| P04 | 20 | 2 | 18 | 6 |
| P05 | 12 | 2 | 12 | 4 |
| P06 | 8 | 1 | 8 | 2 |
| P07 | 12 | 2 | 12 | 4 |
| P08 | 12 | 16 | 24 | 5 |
| P09 | 20 | 24 | 36 | 8 |
| P10 | 12 | 2 | 16 | 4 |
| Total | 134 | 49 | 165 | 47 |

Global: **160 CPU h** (cota 640 core h), **60 GPU h**, **200 h de trabajo**
incluidas verificaciones/reintentos, **60 GiB nuevos**, **28 días naturales**
desde creación (2.419.200 s), incluidos apagados. RAM ≤16 GiB/trabajo;
VRAM ≤min(10 GiB, 85 % de capacidad medida). Descargas de modelos cuentan en
disco. Sin GPU viable, rama bloqueada; no cambiar silenciosamente a CPU.

P08 ≤8 millones de tokens entrada/2 millones salida; P09 otros ≤16/4 millones,
incluidos reintentos y export final. Total 24/6 millones; Q4 fuera de esta versión. Contexto ≤16.384 tokens/autor, salida ≤1.024/call,
lotes deterministas. Piloto técnico de 32 autores train por hash, sin comparar
objetivos, para extrapolar volumen y coste a todos los contextos de folds.
Si excede la cota, parar y proponer nueva versión; no reducir cobertura o saltar
folds para caber. Los reintentos técnicos consumen el mismo presupuesto.

Por tarea: un intento + un reintento técnico idéntico. Fallo científico no admite
reintento como OOM. Máximo dos revisiones Codex por intento, 64 llamadas totales,
timeout 180 s. Dividir por fold/candidato solo si la materialización respeta esa
cota de revisiones; si requiere otra, fijarla antes de habilitar. Reanudar
checkpoints compatibles; no mover ahorro de una rama negativa a búsqueda nueva.

Parar por hash cambiado, folds/máscaras alterados, uso de etiquetas excluidas,
test etiquetado, evidencia insuficiente, extracción incompleta, proceso duplicado,
dependencia obligatoria ausente o cualquier presupuesto agotado. No relajar
protocolo para continuar ni mejorar RMSE. Conservar fallos/OOM/timeouts/nulos.

## Gate obligatorio del supervisor en cada fase

`verify` determinista debe salir distinto de cero ante incumplimiento. La revisión
narrativa de Codex no lo reemplaza. Antes de aceptar cada fase:

1. Plan/evaluador/candidatos/corpus/semillas/folds/máscaras/autores y firmas
   coinciden; dependencias tienen recibos aceptados.
2. Trazas de fit: IDs train/valid/early stop disjuntos, hash de etiquetas del fit;
   transformaciones/modelos auxiliares pertenecen a ese contexto.
3. Calibración por candidato fijo o crossfit completo. Selección/pesos reproducibles
   desde train. Mutar etiquetas externas/test sintético deja configuración,
   pesos y predicciones invariantes; repetir con etiquetas auxiliares excluidas.
4. Cambiar vocabulario/distribución heldout no altera IDF/escaladores/features/
   kernels de train; sí puede alterar su propia transformación/predicción.
5. Reutilización compatible: IDs, orden, cobertura, normalización y hashes reales;
   autor vacío/cero válido cubiertos; sin encoders innecesarios.
6. Contrastes individual + conjunto + ablación reajustada completos, negativos
   incluidos y coste registrado. No se exige ganancia para aprobar.
7. Test sin etiquetas, selección sin OOF externo. Antes de P10 no hay scores
   externos en evidencia/revisión; después no queda selección predictiva.
   Adjuntar pruebas, no únicamente booleanos declarados.

Recibo JSON: `phase`, `protocol_hash`, `dependency_receipts`, `folds_sha256`,
`mask_sha256`, `selection_scope`, `fit_audit`, `leakage_tests`, `artifact_reuse`,
`individual_complete`, `complementarity_complete`, `negative_results_retained`,
`budget`, `external_scores_released`, `violations`, `complete`.
Predicciones/modelos grandes aparte con hashes. Sin datos brutos, etiquetas ni
pickles arbitrarios en el prompt del supervisor.

Las pruebas actuales cubren semántica/fusión; ampliar para corpus, kernels,
MBTI auxiliar, prompts y profesor ROME. Un `test_labels_used=false` no demuestra
aislación. Hashes detectan cambios, no impiden lecturas: limitar APIs de fit y
acceso a objetivos además de firmar archivos.

## Artefactos, orden y habilitación pendiente

Cada experimento guarda manifiesto/configuración, IDs/máscaras/folds internos,
selección, calibraciones por contexto, predicciones por autor/fold, pesos,
contrastes, coste y estado científico. Métricas externas descriptivas por experimento completo, nunca para selección. Salidas en
**directorio nuevo** `experiments/results/research_bigfive_v1/`; históricos intactos.

Orden prioritario P00 → P01 → P02 → P03 → P04 → P05 → P06 → P07 → P08 → P09a →
implementación P09b → P09b → P10. Doce tareas de fase entre dos contratos;
ningún score externo entre contratos. Los límites globales cuentan desde el primero. Cada etapa consume procedimientos/artefactos compatibles, nunca decisiones
del ranking externo anterior. Un fallo opcional usa solo el fallback aquí fijado
y queda visible. Un fallo científico bloquea todo; una dependencia obligatoria
impide declarar estudio completo.

Los bindings y el driver del contrato A se materializan en la revisión v3;
su ejecución requiere superar las comprobaciones técnicas y de compatibilidad.
La autorización de ejecución ya está recibida. **No basta
cambiar `enabled`.** Esta entrega no afirma que métodos ausentes ya puedan
entrenarse con una CLI existente. Ver tareas concretas en PHASES.json.

```autonomy
{
  "enabled": false,
  "reason": "Índice científico; ejecutar el contrato operativo habilitado research/AUTONOMOUS_PLAN_A_FLAT.md. El bloque de este índice no es un segundo supervisor.",
  "max_seconds": 2419200,
  "max_codex_calls": 64,
  "codex_timeout": 180,
  "review_attempts": 2,
  "protected": [
    "docs/autonomy/RESEARCH_PLAN.md",
    "docs/autonomy/research/*",
    "docs/audits/research_readiness_20261209.json",
    "docs/audits/rome_20261209.json",
    "docs/rome_bigfive.md",
    "experiments/autonomy/*.py",
    "experiments/semantic_mil/*.py",
    "experiments/semantic_mil/protocol.json",
    "experiments/joint_fusion/*.py",
    "bigfive/*.py",
    "experiments/scripts/preprocessing/*.py",
    "experiments/scripts/preprocessing/bigfive_results_review.json",
    "experiments/scripts/baselines/*.py",
    "experiments/scripts/features/*.py",
    "experiments/relocation.json",
    "tests/*.py",
    "data/authors_train.csv",
    "data/authors_test.csv",
    "data/features_v3/tfidf_full/folds.csv",
    "data/features_v3/tfidf_full/target_mask_train.npy",
    "data/processed_v3/manifest.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/*/manifest.json",
    "pyproject.toml",
    "uv.lock"
  ],
  "tasks": []
}
```

## Referencias de diseño

- [Alejandro](../analisis_alejandro.md), [semántica](../semantic_mil.md) y
  [fusión conjunta](../joint_semantic_fusion.md): hipótesis y evidencia histórica.
- [Statistics pooling](https://www.isca-archive.org/interspeech_2018/okabe18_interspeech.pdf):
  antecedente media/desviación; su utilidad en LUAR/personality es una hipótesis.
- [IPIP-50 oficial](https://ipip.ori.org/New_IPIP-50-item-scale.htm): ítems y
  claves; fijar copia/hash al materializar.
- [BFI-2, Soto y John](https://www.colby.edu/wp-content/uploads/2013/08/Soto_John_2017.pdf):
  cinco dominios/quince facetas para rúbrica; el inventario exacto de las
  etiquetas de este corpus aún debe acreditarse, no asumir que es BFI-2.
- [ROME v2](https://arxiv.org/html/2512.08814v2): revisar también aislamiento
  de priors/generación condicionada. No adoptar sus splits ni su evaluación.

## Enmienda autorizada v3: auditoría automática y autonomía

La [política de auditoría LLM](research/AUDIT_POLICY.md) sustituye todas las dependencias humanas de las fases P01, P02, P04, P08 y P09a. Ningún arbitraje humano, aceptación manual, publicación o credencial externa es un requisito del estudio exploratorio. Dos modelos locales distintos revisan cada muestra de forma ciega. Se registran coincidencias, kappa descriptivo, discrepancias y dudas. La confianza declarada no es probabilidad calibrada ni validación psicológica humana. Los casos disputados no se utilizan como evidencia admisible. Un fallo de calidad bloquea la rama correspondiente y aplica solo el fallback preregistrado; una violación técnica o de leakage detiene la ejecución. Los resultados se identifican como exploratorios auditados automáticamente. La revisión humana posterior es opcional.

Las auditorías de todas las fases se cargan a la envolvente LLM ya existente de P08 (incluida la auditoría preparatoria P01), sin aumentar ninguna cota global ni reiniciar el contador. Los modelos se descargan secuencialmente y sus pesos cuentan en disco. No se modifican los prompts del generador de evidencias/cuestionarios, el protocolo anidado, las máscaras, los cinco folds, las rejillas predictivas, la protección de test ni las condiciones de parada técnicas. Los contratos anteriores y sus vetos son históricos, no se reescriben ni reanudan con fuentes distintas.

### Corrección técnica v3.1: composición plana

Antes de liberar cualquier métrica externa se detectó acumulación de niveles de CV al encadenar selectores completos entre fases. El primer run A se detuvo mediante el supervisor y su worker; recibos, interrupción y cachés permanecen. La nueva composición mantiene un pool plano de procedimientos primarios, el ancla histórica y las ablaciones reajustadas. Cada fusión y selector sigue crossfitteando el procedimiento completo. El selector anterior se conserva para contrastes marginales, no como una rama recursiva de toda fusión futura. No se eligen componentes mirando RMSE individual ni externo. La regresión sintética atraviesa siete fases con profundidad acotada y conserva los cinco folds, las máscaras, las rejillas y las cotas. El registro `research/revisions/20261210_llm_audit_v3/flat_composition_correction.json` enlaza hashes y la interrupción.


## Enmienda v4 — consumo real y resultados progresivos

Autorizada expresamente por el usuario el 10/12/2026. Se elimina el límite
arbitrario de 25.000 ajustes y el veto basado exclusivamente en ese recuento.
Los ajustes y tokens de inferencia local se registran como telemetría; los
recursos limitantes son horas CPU/GPU, tiempo de ejecución, memoria y disco.
Permanecen las cotas reales originales y el consumo acumulado, sin reinicio:
160 h CPU con cuatro hilos por job, 60 h GPU, 200 h activas, 16 GiB RAM,
GPU <= min(10 GiB,85 %), 60 GiB nuevos y 28 días. Permanecen cotas reales
por fase y límites de contexto/salida por llamada. Tokens no implican gasto
API porque se utilizan modelos locales y el gasto API autorizado es cero.

Se permiten informes RMSE/MAE/Pearson de cada experimento nested completo
tras congelar procedimientos y grids, sin esperar a fases posteriores. Estas
métricas nunca entran en aprendizaje, elección de hiperparámetros, pesos o
configuraciones. La adaptación futura se identifica como exploratoria; no se
presenta un mejor OOF escogido repetidamente como estimación independiente.
Las predicciones se sellan antes de evaluarlas. El test conserva sus etiquetas
inaccesibles, los cinco folds, las máscaras y el crossfit completo no cambian.

Orden práctico: informar predicciones nested individuales ya completas y
compatibles; completar corpus; ejecutar pooling Ridge y selección de posts
independientes con sus adiciones al ensemble original; continuar MBTI,
Kernel/Late Fusion, características restantes e híbrido. La consolidación
contra el híbrido más reciente se conserva como contraste posterior. Las
fases LLM costosas no bloquean estos experimentos. Las ramas aplazadas por
consumo real quedan explícitas y no se marcan científicamente completadas.
Se reutilizan Grams por contexto, grids Ridge multi-alpha, calibraciones
compatibles y respuestas existentes. El supervisor existente no se modifica.
