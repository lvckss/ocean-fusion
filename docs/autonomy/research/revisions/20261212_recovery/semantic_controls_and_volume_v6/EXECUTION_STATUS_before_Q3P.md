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
/ 3 internos. Procedimientos individuales completos, aún pendientes de aceptación
de la fase y complementariedad: Q0 29,48396, Q2 29,47943 y Q3 29,52774 de RMSE medio. Las
26 configuraciones previstas siguen intactas; continúan priors, noaux, selector
y fusiones. Ninguna decisión de arquitectura se toma desde esos scores externos.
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

Los 411 registros globales incluyen versiones y controles repetidos; no son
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
