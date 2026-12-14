# Selección CPU de arquitectura Ridge/MLP

12/12/2026. Trece procedimientos completos y aceptados por el supervisor existente. Nuevo contraste exploratorio declarado antes de sus métricas externas. Mantiene los cuatro encoders; cada contexto selecciona entre los modelos mean-Ridge y mean-MLP originales mediante sus tres folds internos. No equivale al selector histórico con otra capa interna de arquitectura ni completa P05 con Shared/HTSA/GPU e híbrido.

| Procedimiento | RMSE medio | Diferencia frente al base | IC 95 % condicional |
| --- | ---: | ---: | --- |
| Base | 28.97575 | — | — |
| big5_mpnet | 29.93820 | +0.96245 | [+0.78247; +1.14720] |
| mpnet | 30.00959 | +1.03384 | [+0.85528; +1.20907] |
| luar | 29.35725 | +0.38151 | [+0.20596; +0.55808] |
| qwen3 | 29.84280 | +0.86705 | [+0.68040; +1.05929] |
| base+big5_mpnet-global | 28.99287 | +0.01712 | [+0.00124; +0.03230] |
| base+big5_mpnet-trait | 29.02264 | +0.04690 | [+0.02182; +0.07344] |
| base+mpnet-global | 28.98494 | +0.00919 | [-0.00051; +0.01832] |
| base+mpnet-trait | 29.02173 | +0.04598 | [+0.02467; +0.06887] |
| base+luar-global | 28.93130 | -0.04445 | [-0.10989; +0.02210] |
| base+luar-trait | 28.94756 | -0.02819 | [-0.09679; +0.04244] |
| base+qwen3-global | 28.99514 | +0.01940 | [-0.00630; +0.04485] |
| base+qwen3-trait | 29.01587 | +0.04012 | [+0.00510; +0.07537] |

La adición LUAR global obtiene28,93130 frente a28,97575 del base; diferencia−0,04445, IC condicional[−0,10989;+0,02210]. No demuestra mejora independiente y no supera el contraste LUAR S3 anteriormente aceptado. Todos los otros encoders y resultados negativos se conservan; no seleccionan el modelo final.

La arquitectura y sus hiperparámetros se vuelven a seleccionar dentro de cada entrenamiento de fusión. Las calibraciones internas ya seleccionadas no se tratan como predicciones independientes de una rama completa. Cinco folds externos originales, tres internos,1288autores,6404etiquetas observadas y36ausentes; ceros válidos. Normalizadores, parada, épocas y priors pertenecen solo al entrenamiento correspondiente.

Se verificaron13procedimientos/65controles externos de máscaras,40fusiones/240crossfits completos de ramas,80contextos de arquitectura y160calibraciones originales. Antes de reutilizar se rehicieron los hashes de1120checkpoints MLP y80contextos contra la auditoría previamente aceptada; Ridge se valida contra el código/protocolo/fuente/fit/valid/seed/etiquetas/folds/alphas y normalizadores/priors reales. No hubo nuevos entrenamientos de componentes ni embeddings. Las optimizaciones de pesos de fusión y selección sí son cómputo nuevo y están medidas. CUDA no se inicializó.

Los comandos originales de ejecución y verificación consumieron 41.915s de tiempo de proceso de trabajo transcurrido (CPU job). Sus secciones medidas registraban 12.987s; se añadieron una sola vez 28.928s por arranque, preparación y comprobación exhaustiva de hashes fuera de esas secciones. El ajuste conserva fecha, límites, recibos aceptados y snapshots originales; evidencia en revisions/20261212_recovery/semantic_selection_CPU_v7/actual_command_resource_accounting.json. No se atribuye el gasto global compartido a este experimento.

Los doce intervalos usan2000remuestreos pareados por autor, semilla20261125 y máscaras originales. Condicionan en OOF fijo y no corrigen multiplicidad/selección adaptativa ni repiten el entrenamiento completo.

Artefactos en experiments/results/research_bigfive_v1/semantic_selection_cpu_v7, semantic_selection_CPU_paired_uncertainty_v7.json y registro científico agregado. El agregado contiene424filas, con controles y versiones repetidos; no424estudios independientes.

La selección eligió Ridge en los 80 contextos originales (20 por encoder). Las 13 matrices de predicciones se compararon con los controles Ridge aceptados: igualdad bit a bit y diferencia máxima cero. Se ha evaluado un nuevo procedimiento de selección, pero no se deben contar estos resultados como 13 mejoras o predicciones independientes nuevas. Esto no justifica eliminar MLP del híbrido: V8 mantiene todas las arquitecturas elegibles para complementariedad.
