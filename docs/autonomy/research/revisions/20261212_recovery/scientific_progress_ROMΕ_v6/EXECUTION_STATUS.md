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

ROME ya está implementado: mezcla densa de expertos condicionados por preguntas,
regresión continua y pérdidas auxiliares enmascaradas. Sus cinco pruebas
sintéticas pasan, incluido un recorrido real de 5 folds externos / 3 internos.
El supervisor ejecuta `rome_bfi2_v6`: su proceso real está vivo, inicialmente
esperando al proceso GPU actual. Después codificará solo 60 preguntas y entrenará
las 26 configuraciones previstas, con 19 procedimientos individuales y
complementarios. Aún no hay métricas predictivas reales de ROME. Nunca recibirá
respuestas ni máscaras LLM del autor predicho; Q0/noaux tampoco las leen al
entrenar. El hook formal P09b está añadido y su prueba separada pasa; la
integración completa con el híbrido queda pendiente de un contrato posterior.

Las respuestas BFI-2 de los 1611 autores ya están aceptadas y verificadas:
1288 train y 323 test, sin etiquetas test. No se regeneran. La generación test no
modifica la matriz de entrenamiento. Quedan los otros dos inventarios, sus cuatro
planes preparados, comparación completa de 77 configuraciones y auditoría de
soporte de 200 pares equilibrados entre inventarios; no se sustituye por cobertura.

`autonomous_core_v6` mantiene P00/P01/P02 aceptados y P03 en ejecución real.
La auditoría MBTI falló su umbral; el núcleo conserva M4 cero. La auditoría
P04 original de 150 muestras tiene 268/300 votos almacenados en esta observación.
Es consenso de modelos, sin presentarlo como validación humana. El plan de
integración exacta P04 está preparado y requiere las aceptaciones originales.

Ambos bloques MLP CPU terminaron y están aceptados, con 26 informes.
La adición LUAR S3 al base obtiene 28,90046; diferencia −0,07529 e intervalo
condicional [−0,13256; −0,01964]. S3 solo obtiene 29,52187, ejemplo de
complementariedad pese a peor resultado individual.
[Pooling](results/POOLING_MLP_CPU_V6.md). El mínimo bruto 28,31530 utiliza una
fuente MBTI que falló calidad y permanece excluida del núcleo formal.

Los 407 registros globales incluyen versiones y controles repetidos; no son
407 experimentos independientes. Todos los scores externos son descriptivos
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
