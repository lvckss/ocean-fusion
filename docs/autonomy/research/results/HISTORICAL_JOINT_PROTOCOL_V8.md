# Comparabilidad de la fusión histórica con el protocolo actual

12/12/2026. Diagnóstico de compatibilidad sobre artefactos existentes, sin entrenamientos, inferencia, generación de embeddings ni etiquetas test. No es un experimento predictivo nuevo ni una aceptación de resultados por el supervisor.

Se verificaron los 25 contextos originales (cinco ramas semánticas por cinco folds externos) y los ámbitos de entrenamiento de las 68 fusiones, 340 pares procedimiento-fold. Se reprodujeron las selecciones de candidatos, matrices de calibración y predicciones externas originales. Los hashes de etiquetas pertenecen al entrenamiento externo y las predicciones semánticas coinciden exactamente con las OOF guardadas. Se conserva el RMSE histórico 28,8578625519 de `original__global__all`.

El diseño histórico selecciona la columna de cada candidato usando el error de todos los autores del entrenamiento externo y utiliza esa calibración seleccionada para ajustar la fusión. Cada fila meta participa, por tanto, en la selección del candidato cuya predicción recibe. Al retirar las filas de cada meta-fold de este cálculo descriptivo, la elección cambia en ocho de los 75 casos examinados. Esta comprobación no es una nueva calibración ni sustituye el reajuste completo de las ramas. La base compuesta histórica también ajusta sus pesos sobre las mismas filas meta.

El protocolo vigente exige cross-fitting de todo el procedimiento afinado: para predecir una fila de calibración de fusión, la selección de hiperparámetros y los pesos de las ramas compuestas deben aprenderse sin ella. Los diseños históricos no satisfacen ese requisito más estricto y no pueden reutilizarse como si fueran sus calibraciones. Los modelos y primitivas individuales siguen siendo reutilizables cuando sus firmas concretas de ajuste coinciden, como ya se está haciendo.

Esto demuestra una diferencia de procedimiento. No demuestra uso de etiquetas externas o test ni invalida la evaluación histórica de su propio procedimiento: sus folds externos permanecen separados del ajuste. El mínimo histórico se conserva como contexto exploratorio, sin incorporarlo al ranking de nuevos bloques admitidos ni promover un ganador por OOF. El menor RMSE descriptivo de esos bloques nuevos sigue siendo 28,8967344958, base+Q0 global, control sin cuestionario; el híbrido final todavía no está completado.

La evidencia completa y el script reproducible están en `revisions/20261212_recovery/historical_joint_fusion_protocol_v8/actual_historical_scope_checks.json` y `audit.py`. Los artefactos históricos no se modificaron.
