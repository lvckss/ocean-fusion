# ROME BFI-2: decisiones anteriores al entrenamiento

12/12/2026. Q1 BFI-2 está terminado y aceptado: 19 procedimientos, 60 fusiones
externas y 360 crossfits completos de ramas. El recibo vecino fija su evidencia.
Esto autoriza la implementación; no completa P09 ni los otros inventarios.

Se mantienen las 26 configuraciones del diseño del 09/12: Q0 (2), Q2 (4),
Q3 (8), Q3-P (8), Q3 sin auxiliar (4). Índices globales estables 0..25,
anchura 16, dropout 0,2, los dos AdamW históricos, máximo 25 épocas y paciencia
5 por etapa. Semillas, fracción de parada 0,2, 5 folds externos originales y
3 internos conservados. La mezcla de expertos es densa, como el código oficial
0827cf13c722a940a58b44fd0054b32bb5ced979; las salidas son regresiones continuas.

Precisiones necesarias de implementación, fijadas antes de entrenar ROME:

- Answer predice respuestas crudas normalizadas a [-1,1]. SmoothL1 se promedia
  por autor sobre ítems observados y después sobre autores con alguna respuesta.
  Parada Answer: RMSE de ítems normalizados con igual peso por autor,
  mejora mínima 0,01 en esa escala. Detect usa el RMSE medio por rasgo en 0..100
  con mejora mínima 0,01; entrenamiento MSE enmascarado dividido por 100².
  Si no hay ítems observados en la parada auxiliar, se conserva la primera
  época; si no los hay en el fit, se omite Answer. Nunca se consultan etiquetas
  de otro subconjunto para resolver esa ausencia.
- Batch lógico 64 autores para estas redes de medias, sin padding de posts.
  Los dos estadios tienen optimizadores AdamW nuevos. Las épocas de cada uno
  se seleccionan dentro del train interno; refit y réplica reutilizan esas épocas.
- Q0 y Q3 sin auxiliar no leen respuestas ni máscaras del profesor, tampoco
  para preentrenar. El último es un control sin supervisión auxiliar completo.
- Ningún forward/predict acepta respuestas LLM o máscaras del autor predicho.
  Para Q2/Q3/Q3-P, disponibilidad de un ítem significa observado alguna vez
  en el entrenamiento efectivo, combinado con existencia de posts del autor.
  Las máscaras individuales sirven exclusivamente para calcular la pérdida
  auxiliar. Para Q3 sin auxiliar, disponibilidad uniforme, sin leer al profesor.
  Esto hace posible inferir para nuevos autores sin ejecutar el LLM.
- Cabezas por dominio: fusión gated del tronco LUAR y las doce respuestas
  predichas orientadas según la clave BFI-2, más doce indicadores de disponibilidad.
  Los priors uniformes o correlacionales se normalizan dentro del dominio y
  se multiplican por 12 para preservar escala unitaria uniforme. No se presume
  fiabilidad a partir de una única generación greedy.
- Normalización por momentos de posts equilibrados por autor, ajustada solo
  en train, idéntica a la rutina nativa. Autores sin posts reciben el prior Big Five
  del train. No se descartan etiquetas cero ni autores con respuestas nulas.
- Checkpoints y cachés distinguen dispositivo/precisión y firmas de todos los
  inputs efectivos de fit/parada. No se reutiliza un modelo porque produzca un
  RMSE parecido. Los controles sin auxiliar no dependen de respuestas excluidas.
- BFI-2 sigue siendo el inventario neuronal fijado previamente por constructos;
  no se selecciona desde el ranking externo de Q1. Reportes exploratorios,
  individuales y complementarios, conservan todos los negativos.

La GPU sigue ocupada por la auditoría P04. Desarrollo y pruebas sintéticas en
CPU; codificación de solo 60 preguntas MPNet y entrenamiento científico tras
liberarse la GPU, bajo el supervisor existente y los presupuestos acumulados.
No se modifican fuentes congeladas por contratos activos ni el supervisor.
