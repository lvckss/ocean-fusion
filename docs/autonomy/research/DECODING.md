# Implementación de salida estructurada Q1 — 10/12/2026

Tras fallar el smoke con el prompt literal, se incorpora un decodificador de
forma `questionnaire-json-v1` antes de inferir sobre autores reales. Es una nueva
versión de implementación y contrato, no una reinterpretación de los outputs
fallidos. No se han observado scores externos ni etiquetas para tomar esta decisión.

Se conservan checkpoint/revisión, prompts literales firmados, escalas, greedy
`do_sample=false`, 1024 tokens y un único retry. Se mantienen los cinco folds,
máscaras, selección interna, métricas y criterios de aceptación psicológica.

La función nativa `prefix_allowed_tokens_fn` de Transformers restringe tokens a:

- Tres arrays exactamente alineados, con IDs de ítem fijos y conocidos.
- Valores dentro de la escala o `null`, elegidos por el modelo.
- Un soporte principal por respuesta observada, elegido entre posts presentes;
  una abstención lleva array vacío. Sin texto, solo se permite abstención.
- Claves, delimitadores y final de JSON correctos. Ningún texto pasado se repara,
  rellena ni acepta post hoc. El parser independiente sigue rechazando datos inválidos.

El decodificador es una máquina finita en el worker científico; no añade un
supervisor, servidor, framework ni dependencia. Está firmado en la nueva versión
junto a sus pruebas y al nuevo campo de PHASES.json. Las versiones previas quedan
terminales y sus fuentes se conservan; no se reanudan con fuentes cambiadas.

La validez sintáctica por construcción **no acredita apoyo semántico**. Una cita
existente puede ser irrelevante. Se mantiene la auditoría LLM doble de la versión 3, la abstención,
la auditoría por autor-ítem y el umbral psicológico original. Si falla el nuevo
smoke o cualquier límite, el nuevo contrato también se detiene.
