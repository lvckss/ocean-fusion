# Autonomía científica vigente

Autorización expresa del usuario,10/12/2026. El agente decide implementaciones,
hiperparámetros, arquitecturas, optimizaciones, orden y presupuestos locales,
sin consultar al usuario. Si una variante es inviable, registra el motivo y
continúa las demás. No se crean supervisores ni gates nuevos.

Restricciones innegociables: integridad de datos; nested CV con los cinco
folds externos originales y selección interna sin leakage; prevención de
leakage en todas las transformaciones y reutilizaciones; protección de las
etiquetas de test. No se realizan compras ni llamadas a APIs de pago sin
autorización. La inferencia es local y Codex usa sesión ChatGPT, no API key.

Las cotas locales del plan son asignaciones operativas revisables a partir
del consumo real, no motivos para abandonar el estudio entero. Toda revisión
conserva consumo y fecha inicial, fuentes previas y trazabilidad. Los ajustes
y tokens locales son telemetría. Se conservan negativos y todas las opciones
de complementariedad; una métrica individual débil no elimina un modelo.

Los informes externos por experimento son descriptivos. Nunca se utilizan
para optimizar hiperparámetros, componentes o pesos y luego presentar esos
mismos scores como estimaciones independientes de una selección repetida.
Las decisiones adaptativas se registran como exploratorias. Se completa
primero una comparación real Ridge/CatBoost sobre respuestas inferidas antes
de implementar ROME. Las preparaciones o chunks no equivalen a esos modelos.
