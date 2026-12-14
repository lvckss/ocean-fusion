# Ejecución científica vigente

Actualizado el 12/12/2026. Objetivo completo activo, sin dependencia humana y sin
compras. Supervisor original intacto. Los estados anteriores se conservan en
las revisiones auditables; este documento describe el estado actual.

Q1 BFI-2 Ridge/CatBoost está completo y aceptado: 44 configuraciones,
19 procedimientos y verificación real de 60 fusiones / 360 crossfits de ramas.
Todos los resultados y los 18 contrastes de incertidumbre están exportados.
[Informe completo](results/Q1_BFI2_FIRST_V6.md). Su mejor adición descriptiva
obtiene 28,96374 frente a 28,97575 del base; IC condicional de la diferencia
[−0,07327; +0,04719]. No acredita una mejora independiente.

ROME está implementado y entrena realmente en GPU con `rome_bfi2_v6`.
Solo se codificaron las 60 preguntas nuevas; se reutilizan LUAR y todos los posts.
Sus cinco pruebas sintéticas pasan, incluido un recorrido real de 5 folds externos
/ 3 internos. Hay once de los diecinueve procedimientos calculados, todavía sin
aceptación de la fase: Q0 29,48396, Q2 29,47943, Q3 29,52774, Q3-P 29,58270,
Q3-noaux 29,77622 y selector de las 26 configuraciones 29,52307 de RMSE medio.
Adiciones globales: Q0 28,89673 y Q2 28,90077, provisionales. Las 26
configuraciones previstas siguen intactas; continúan las restantes fusiones y
su verificación. Ninguna decisión de arquitectura se toma desde esos scores externos.
Q0/noaux no leen respuestas LLM; en inferencia ningún modelo recibe respuestas
ni máscaras del autor predicho.

La comparación de los tres inventarios ya tiene método, verificador y contrato
preparados: 77 configuraciones, 31 procedimientos. Sus dos pruebas pasan. Se
reprodujeron exactamente 44 puntos BFI-2 reales con cero ajustes nuevos para
un contexto original outer0/meta0; no acredita todavía la comparación completa.
Faltan los productores IPIP50 y ROME-MBTI60. El adaptador de reutilización formal
P09 está implementado y sus dos pruebas pasan: conserva la auditoría .9 sobre
200 pares exclusivamente train, balance 67/67/66. Aún no se ha ejecutado. El hook
formal ROME existe; ambas extensiones se congelarán en un contrato posterior.

Las respuestas BFI-2 de los 1611 autores ya están aceptadas y verificadas:
1288 train y 323 test, sin etiquetas test. No se regeneran. La generación test no
modifica la matriz de entrenamiento. Quedan los otros dos inventarios, sus cuatro
planes preparados, comparación completa de 77 configuraciones y auditoría de
soporte de 200 pares equilibrados entre inventarios; no se sustituye por cobertura.

`autonomous_core_v6` mantiene P00/P01/P02 aceptados y P03 en ejecución real.
La auditoría MBTI falló su umbral; el núcleo conserva M4 cero. La auditoría P04 original de 150 muestras y 300 votos está aceptada en V8.
Conserva 124 acuerdos, 26 discrepancias, 134 casos dudosos y 16 consensos
favorables. La confianza es autodeclarada, no calibrada ni humana. El umbral 0,0
solo registra cierre descriptivo y no valida respaldo psicológico. Se conservan
los vetos V6/V7: V6 omitía recuentos/confianza; V7 contó erróneamente el listado
inline, que Python verifica como 300 archivos. V8 conserva el listado en sidecar
con hash, como el certificado de corpus existente, sin regeneración.
Los datos exactos ya están copiados y verificados para P04; sigue faltando P03
aceptado antes de iniciar la fase predictiva completa.

Ambos bloques MLP CPU terminaron y están aceptados, con 26 informes.
La adición LUAR S3 al base obtiene 28,90046; diferencia −0,07529 e intervalo
condicional [−0,13256; −0,01964]. S3 solo obtiene 29,52187, ejemplo de
complementariedad pese a peor resultado individual.
[Pooling](results/POOLING_MLP_CPU_V6.md). El mínimo bruto 28,31530 utiliza una
fuente MBTI que falló calidad y permanece excluida del núcleo formal.

Los 459 registros globales incluyen versiones y controles repetidos; no son
411 experimentos independientes. Todos los scores externos son descriptivos
exploratorios, sin ajustar pesos/hiperparámetros desde OOF. Los intervalos
condicionan en predicciones fijas y no corrigen selección adaptativa.

Quedan integración P04–P10, atención semántica, híbrido, evidencias psicológicas
LLM, inventarios, auditoría de soporte, evaluación y exportación final sin
etiquetas test. Los 1008 checkpoints históricos CUDA verificados se reutilizarán
solo con firmas exactas; no se aliasan contextos de atención con distintos
anchors. La previsión GPU adicional de Shared/HTSA exige reasignar la asignación
local P05 en una frontera de contratos terminados, conservando el consumo y
sin modificar fuentes congeladas durante ejecuciones activas.

Estado y siguientes acciones: `experiments/results/research_bigfive_v1/agent_continuation.json`.

## Continuación y preparación verificadas

`teacher_ipip50_train_v7` ya está lanzado por el supervisor existente y espera
el recurso GPU. Su comando reutiliza la espera original y la identidad real del
worker ROME completo, que incluye entrenamiento y verificador. No está generando
respuestas todavía ni depende del éxito científico de ROME. Cuando el worker
termine y no haya procesos CUDA, comenzará la generación original por lotes de
cuatro para los 1288 autores train. La revisión V7 conserva plan V6, hashes,
comando, identidad del predecesor y ausencia de cambios al supervisor.

Los contextos E1/E2 están completos: 1611 autores y 3222 contextos, todos
comparados con el empaquetado original y posteriormente rehechos sus hashes.
Preparación CPU de 934,17 segundos; cero llamadas LLM, embeddings o etiquetas.
Se redujeron lecturas y tokenizaciones repetidas mediante caché por autor; no se
afirma una aceleración total de inferencia medida. La generación E1/E2 y su
auditoría siguen pendientes.

La extensión prospectiva `jobs/hybrid_semantics.py` conserva el suite P05 y
selecciona arquitectura e hiperparámetros sobre los mismos tres folds internos.
No equivale numéricamente al selector histórico con otra capa interna de CV;
se declara nueva variante exploratoria. La fusión sigue haciendo cross-fitting
de la selección completa de cada rama. Reutiliza contextos/pesos GPU exactamente
compatibles y contextos Ridge CPU originales en lectura, incluso cuando otra
rama del mismo proceso haya inicializado CUDA. Sus cuatro pruebas sintéticas
pasan, con ajuste neuronal real de prueba, reconstrucción de tres crossfits de
fusión y rechazo de artefactos alterados. No son resultados predictivos reales
de P05. Falta su contrato formal y resolver la asignación local en una frontera
de contratos terminados; las fuentes congeladas actuales permanecen intactas.

La auditoría P01 tiene consenso favorable 0,40426 frente al umbral 0,95 y
acuerdo entre revisores 0,86436: el acuerdo no es precisión humana. Sus 51
discrepancias y 217 casos dudosos se conservan; C1 permanece excluido y se usa C0.

## Controles semánticos y E0

El control de volumen E0 está completo y aceptado, con cuatro procedimientos.
E0 solo: 30,42059. Su adición global reproduce exactamente el base (28,97575);
la adición por rasgo obtiene 28,99366. Se conservan todos los negativos y los
intervalos condicionales de los tres contrastes. Verificación real de diez
fusiones y sesenta crossfits completos, sin nuevos ajustes en el verificador.
[Informe](results/EVIDENCE_VOLUME_V6.md). No completa la evidencia E1/E2 de P08.

La comparación GPU de los doce modelos originales MLP/Shared/HTSA está
implementada y preparada, no ejecutada: 37 procedimientos. Dos pruebas CPU
pasan y 60 modelos históricos seleccionados (12 familias x 5 folds) verifican
las firmas nativas y buffers sin inferencia ni CUDA. La asignación local P05
se ajustará de forma auditable en la frontera de contratos antes de iniciar;
no se altera PHASES.json protegido ni se recorta la evaluación.

Se enlazaron 6028 cachés de primitivas compatibles hacia el núcleo activo,
sin sobrescribir archivos ni cambiar código. Las claves originales comprueban
los inputs y ámbitos exactos. No se ha medido una aceleración total. El adaptador
formal reutiliza también E0: once puntos reales reproducidos con cero ajustes
en un contexto original outer0/meta0; no es una verificación de toda la fase.


## Selección CPU de arquitectura y siguiente híbrido

`semantic_selection_cpu_v7` terminó y está aceptado. Trece procedimientos,
40 fusiones y 240 crossfits completos, con 80 contextos de selección y 160
calibraciones verificadas. No se repitieron entrenamientos de componentes.
El selector interno eligió Ridge en los 80 contextos: las 13 predicciones
reproducen exactamente los controles Ridge ya aceptados, diferencia máxima
cero. Es una evaluación negativa de selección de arquitectura, no trece mejoras
predictivas independientes. LUAR global obtiene 28,93130 e IC condicional de la
diferencia [−0,10989; +0,02210]. Todos los contrastes están exportados.
[Informe completo](results/SEMANTIC_SELECTION_CPU_V7.md).

El tiempo de los comandos de ejecución y verificación fue 41,915 segundos.
Se añadieron al ledger una sola vez 28,928 segundos de arranque/preparación y
hashes que quedaban fuera de las secciones medidas. No se alteraron límites,
fecha, recibos aceptados ni snapshots históricos. El agregado tiene 424 filas,
con versiones y controles repetidos.

La variante formal prospectiva P05 V8 mantiene las 16 arquitecturas como ramas
de la fusión, incluyendo MLP aunque pierda en RMSE individual interno. Los
selectores por encoder quedan como diagnósticos. Conserva los 51 nombres de
contraste originales y añade 16 ablaciones de arquitectura: 67 procedimientos,
con cuatro ablaciones por grupo de encoder. Una prueba real del grafo de
producción verifica esta cobertura sin entrenar, inferir o inicializar CUDA.
El verificador reutiliza la auditoría nativa para todos los contextos profundos
de las doce familias neuronales; todavía no se ha ejecutado esa validación
científica completa. V7 y sus resultados CPU permanecen intactos.

`AUTONOMOUS_HYBRID_ALL_ARCHITECTURES_V8.md` está preparado, sin iniciar. Requiere
P03/P04 genuinamente aceptados, su enlace al contrato padre, GPU libre y la
reasignación computacional local en una frontera de contratos terminados. No
se permite reducir el protocolo para caber en las dos horas GPU antiguas de
P05, ni modificar PHASES mientras contratos vivos lo protegen. No hay revisión
ni autorización humana pendiente. ROME y P03 continúan; IPIP50 espera GPU.


## Entradas P07 aceptadas e integración entre contratos

`retrieval_features_v8` terminó y está aceptado. Reutiliza seis selecciones,
12 momentos semánticos, seis documentos seleccionados y 12 almacenes de cuentas
word/char y primeras posiciones. Verifica 9666 pares autor-selección para los
1611 autores. Los 18 componentes conservan sus identidades originales; los
12 Grams de entrenamiento/validación y el vocabulario/IDF coinciden bit a bit
con el código de referencia en outerfold0. No se leyeron etiquetas ni se
hicieron nuevas selecciones, embeddings, modelos o llamadas CUDA. Esto es
preparación de entradas, no nueva evaluación predictiva completa P07.

La integración real del lector ha reproducido 360 contextos seleccionados
originales de esos 18 componentes y 90 predicciones externas bit a bit, usando
sus auditorías de entrenamiento originales sin cargar valores de etiquetas ni
llamar predictores. Los ámbitos nuevos siguen requiriendo ajustes locales.

La extensión `retrieval_cached_study.py` está preparada para P06/P07 y fases
posteriores. Conserva los ocho componentes/27 procedimientos P06, con contextos
CUDA explícitos y auditoría profunda de sus cuatro familias MLP, y los
21 componentes/65 procedimientos P07. Cuatro pruebas CPU verifican el grafo,
replay de primitivas, rechazo de cambios, rutas de ancestros y reutilización de
cuestionarios. Se corrigieron las rutas relativas de predicciones para que P10
pueda leerlas desde su origen realmente aceptado sin copiar estados. P09b/P10
reutilizan el cuestionario y votos ya aceptados, con auditoría nueva deshabilitada
en ese lector. P09a exportará explícitamente su booleano de calidad desde el
canonical original. Las fases completas no se han ejecutado aún.

ROME lleva 15/19 procedimientos, todavía sin aceptación. Adiciones Q3-P:
global 28,96037 y por rasgo 28,97762. P03 continúa en la primera comparación
adaptativa base+F1. El diagnóstico encontró cuatro contextos de pesos guardados
de un mínimo de treinta y ninguna caché completa de baseline disponible fuera
de las 468 ya presentes. No se cambian fuentes activas ni se fuerza una parada
por el mero tiempo de observación. IPIP50 sigue esperando la GPU.


## ROME y Kernel/Late completados

ROME BFI-2 ha terminado y está aceptado: 19 procedimientos, 120 contextos,
6480 referencias de checkpoints, 60 fusiones y 360 crossfits verificados sin
nuevos ajustes en el verificador. El mínimo admitido descriptivo es ahora
28,89673, base+Q0 global, control sin cuestionario. Q2 global obtiene 28,90077;
la diferencia frente a Q0 es +0,00403, IC condicional [−0,04723; +0,05734].
No se demuestra ventaja de las respuestas sobre el control. Se exportan los
18 contrastes frente al base y 21 controles, con todos los negativos.
[Informe completo](results/ROME_BFI2_V6.md). No completa P09 ni la validación
psicológica o consolidación final; los intervalos no corrigen adaptividad.

La comparación independiente Kernel/Late con M4 cero también está aceptada:
16 procedimientos, 80 máscaras externas, 50 fusiones/300 crossfits y
40 contextos Late/480 crossfits de sus cuatro ramas. F2 individual obtiene
28,98783 frente a 29,18079 de Late global. Su adición global obtiene 28,92181;
IC condicional frente al base [−0,13010; +0,02155], sin mejora independiente
establecida. [Informe](results/KERNEL_LATE_ZERO_MBTI_V8.md). No completa el
P03 adaptativo ni sus ablaciones. Tras comprobar ocho identidades exactas se
enlazaron 19829 archivos completos compatibles al núcleo activo sin sobrescribir
los 92001 existentes, sin nuevo fitting ni cambio de protocolo/proceso.

IPIP50 train ya está generando realmente en la GPU. ROME-MBTI60 train V7 está
en espera del worker IPIP50 completo, incluida su verificación, con identidad
real fija. La prioridad son ambos rosters train aceptados para iniciar la
comparación de 77 configuraciones sin esperar a los dos rosters test pendientes.
Solo hay un proceso de cómputo GPU; no se necesita intervención humana. El
agregado tiene 459 filas, con versiones/controles repetidos, no 459 estudios
independientes. P03 adaptativo sigue en marcha y las fases posteriores siguen
pendientes de sus fuentes y prerrequisitos reales.


## Ablaciones M4 cero en ejecución

Se han lanzado los 37 procedimientos de `MATCHED_KERNEL_ABLATIONS_ZERO_MBTI_V8.md` en `matched_kernel_ablations_zero_mbti_v8`, mediante el supervisor existente. Se conservan las cuatro retiradas de bloques, Kernel y ambos modos Late, sus rendimientos individuales y los dos complementos fijos al ensemble. Referencia completa de 16 procedimientos y exclusión P02 realmente aceptadas; fuentes activas, folds, máscaras y evaluación intactos. El worker real está confirmado vivo; todavía no hay aceptación ni resultados completos de estas 37 ablaciones.

Se han corregido campos escalares históricos contradictorios: ROME sí está implementado y sus 19 procedimientos aceptados; Q1 BFI-2 completó 19; la auditoría P04 terminó con 300 votos. Los estados y recibos históricos permanecen archivados. El mínimo 28,89673 corresponde a los bloques nuevos admitidos del estudio; no sustituye los mínimos históricos del repositorio sin revisar su comparabilidad. P03 y ambos inventarios continúan como antes; el estudio completo sigue pendiente.


## Secuencia GPU restante lanzada

Se han lanzado tres contratos con el supervisor existente: `teacher_ipip50_test_v7`, `teacher_rome_mbti60_test_v7` y `evidence_generation_v6` (plan V7). Sus comandos reales están vivos y esperan usando el serializador existente, cada uno vinculado a la identidad del worker anterior completo, incluida su verificación. Orden: IPIP train → ROME-MBTI train → IPIP test → ROME-MBTI test → E1/E2. Solo IPIP train genera ahora; los demás no inicializan CUDA. No hay dependencia del éxito científico del predecesor.

Se conservan los planes V6 y se registran hashes V7. No se modifican generadores, modelos, prompts, batches, contextos, fuentes activas, presupuestos ni nested CV. Los textos test carecen de etiquetas y no entran en la comparación CV. All77 debe arrancar en CPU tras ambas aceptaciones train, sin esperar test. E1/E2 reutiliza sus 3222 contextos; mantiene los reintentos y paradas originales y el fallback E0 si corresponde. Esto es puesta en ejecución, no certificación de generación ni P08/P09 completo.


## Comparabilidad histórica comprobada

Se han verificado 25 contextos semánticos y los 340 ámbitos externos de las 68 fusiones históricas. Se conserva 28,85786 como evaluación de su procedimiento histórico. Sus calibraciones seleccionan candidatos con todos los autores de entrenamiento externo y no equivalen al cross-fitting completo de ramas afinadas exigido ahora: no se incorporan al ranking actual. No se afirma leakage externo o test ni se alteran los artefactos históricos. Las primitivas con firmas de ajuste idénticas siguen siendo reutilizables. [Diagnóstico y límites](results/HISTORICAL_JOINT_PROTOCOL_V8.md). No se entrenó ningún modelo.


## Híbrido conjunto CPU en ejecución

Se ha lanzado `joint_cpu_v8` bajo `JOINT_CPU_ALL28_V8.md`: 28 ramas y 92 procedimientos, incluyendo todos los rendimientos individuales y las fusiones global/por rasgo, con retirada de cada rama y de cada grupo. Ninguna rama se elimina por su RMSE individual. Se conservan base, cinco kernels/Late con M4 cero, ocho semánticas Ridge/MLP, ocho poolings Ridge/MLP y seis familias/control BFI-2. Es exploratorio tras experimentos previos y no completa la consolidación formal con atención/ROME/evidencias.

Antes de lanzar se recuperaron realmente 112 contextos de outer0 y sus tres ámbitos meta, sin ajustes nuevos ni cálculo de métricas externas. Dos pruebas verifican el camino de más de ocho ramas, aislamiento del memoizador por valores de etiquetas/máscaras y rechazo de pesos corruptos. El worker está vivo. La evaluación completa conserva cinco folds externos, tres internos, máscaras y cross-fitting de las ramas afinadas; reutiliza las clases, estimadores, fuentes y supervisor existentes. El presupuesto es el P05/global original, sin alterar fuentes de trabajos activos. Aún no hay resultados completos ni aceptación.


## Híbrido CPU: cálculo terminado, evidencia completándose

V8 terminó los 92 procedimientos y la verificación: 460 máscaras/predicciones externas, 320 contextos de pesos, 25260 referencias de crossfits y 560 contextos primitivos distintos; además, 160 contextos CPU/2240 referencias de checkpoints. No hubo ajustes nuevos de regresores. La revisión automática rechazó el JSON por omitir los resultados de dos pruebas y las cifras acumuladas de recursos; esos archivos existían, pero el revisor solo recibe JSON. Se conserva el rechazo original.

`joint_cpu_v9_certificate` está ejecutándose con un nuevo contrato que copia tras verificar los hashes los 92 resultados, vuelve a ejecutar el verificador original sin entrenar y publica pruebas y cifras de recursos en el JSON. No se modifican V8, los modelos, fuentes científicas, máscaras, evaluación, umbrales o presupuestos. La aceptación y exportación siguen pendientes. Los cálculos dan 28,87497 global y 28,94836 por rasgo para la fusión de todas las ramas; todavía no se presentan como resultados aceptados.


## Híbrido CPU aceptado y exportado

`joint_cpu_v10_certificate` está completo y aceptado: 92 procedimientos, 460 máscaras/predicciones externas, 320 contextos de pesos y 25260 referencias de crossfits completos, con 560 contextos primitivos distintos y 160 contextos CPU/2240 referencias de checkpoints auditados. No hubo ajustes nuevos de primitivas; los nuevos pesos se aprendieron solo con entrenamiento. Se resolvieron las omisiones de evidencia de V8/V9 conservando sus rechazos, sin cambiar fuentes científicas, protocolo ni presupuestos.

La fusión global de todas las ramas obtiene **28,87497**, frente a 28,97575 del base; diferencia −0,10077, IC condicional [−0,19418; −0,00343]. El mínimo descriptivo de los 92 es 28,86815 sin grupo cuestionario global, cuya diferencia respecto al conjunto completo tiene IC [−0,01900; +0,00487]. No se selecciona ese subconjunto como ganador. Retirar Kernel/Late empeora +0,07779 global, IC [0,01404; 0,14271]. Son resultados exploratorios, sin corrección de adaptividad o multiplicidad.

Se han exportado todos los 92 informes, 91 contrastes frente al base y 94 ablaciones/modalidades. El agregado tiene 551 filas con versiones/controles repetidos; los 92 procedimientos dan 77 hashes OOF distintos, no réplicas independientes. [Informe completo](results/JOINT_CPU_ALL28_V10.md). Las fases formales restantes siguen pendientes; Kernel/Late ablaciones e IPIP continúan.


## Ablaciones M4 cero aceptadas y exportadas

`matched_kernel_ablations_zero_mbti_v8` ha completado y aceptado los 37 procedimientos: 185 máscaras/predicciones externas, 120 fusiones/720 crossfits y 160 contextos Late/1440 crossfits de sus tres ramas, sin nuevos ajustes en el verificador. Se conservan todas las retiradas y negativos. Retirar palabras empeora los tres individuales; retirar estilo empeora Kernel +0,18956, IC [0,09339; 0,28476]. La mejor estimación puntual del bloque es 28,89853 al añadir Kernel sin caracteres al base, sin seleccionarlo como ganador. Retirar M4 cero no mide información MBTI.

Se han exportado 37 informes, 36 contrastes frente al base y 60 controles frente a los completos y entre Kernel/Late, todos condicionales exploratorios. El agregado tiene 588 filas con versiones/controles repetidos. [Informe](results/KERNEL_ABLATIONS_ZERO_MBTI_V8.md). El P03 adaptativo original continúa y las fases formales posteriores siguen pendientes.


## P03 retomado con reutilización exacta y esperas GPU corregidas

El núcleo activo es ahora `autonomous_core_grid_v8` bajo `AUTONOMOUS_CORE_GRID_REUSE_V8.md`. El worker anterior se detuvo ordenadamente después de comprobar el ahorro y la equivalencia, conservando todos sus parciales, cachés, recibos aceptados y recursos. No fue un reinicio por timeout de observación. Los 31 procedimientos completos conservan sus identidades. En un contexto real, predicciones, calibración, pesos y selecciones coinciden bit a bit; tiempo 14,561 frente a 6,177 segundos. Dos pruebas verifican las cinco familias nativas y el aislamiento de etiquetas/máscaras. Solo se evita reajustar puntos ya disponibles en la cuadrícula CV de su entrenamiento exacto; se usan los índices seleccionados por cada hijo, no una selección con todas las etiquetas externas. No se afirma una aceleración total de P03.

Tres workers que solo esperaban GPU se detuvieron antes de generar y se sustituyeron por V8 con el mismo supervisor y generadores. La espera sigue contando contra el presupuesto global, mientras el cómputo efectivo sigue en P09/P08. Todos los cargos, límites y fecha originales se conservan. En 190,900 segundos se observaron 573,654 segundos nuevos de espera global de los tres jobs y cero incremento P08; P09 solo añadió la espera del worker train original. IPIP y ROME-MBTI train no se detuvieron. Orden: IPIP train → ROME-MBTI train → IPIP test V8 → ROME-MBTI test V8 → E1/E2 V8.

El lector histórico fue restaurado exactamente a su hash aceptado. La extensión nueva `evidence_reuse_v8.py` descubre productores realmente aceptados y mantiene las verificaciones originales y negativos; también delega en los métodos completos existentes con la caché optimizada. Nueve pruebas de integración pasaron. Se prepararon nuevos enlaces/planes de P04/P05/P06/P07, aún sin ejecutar: P04 reutiliza 304 archivos de la auditoría de 150 muestras/300 votos. Los estados de aprobación no se copian. Los planes viejos, vetos y paradas técnicas permanecen archivados. Nested CV, folds, máscaras, test, modelos, candidatos, objetivos y presupuestos permanecen intactos.
