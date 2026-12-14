# Estado científico actual — investigación autónoma Big Five

La investigación continúa. **Menor RMSE medio observado: 28,315295**, ensemble original + kernel sin estilo, en la ablación prefijada correspondiente. Frente al anterior base+F1 global (28,316021), la diferencia es−0,000725, con intervalo95% condicional [−0,006635;0,005547]: no sustenta una mejora real ni retirar estilo. La base obtiene28,975749. Todos son contrastes descriptivos anidados; el mínimo entre sucesivos experimentos no es una estimación independiente de seleccionar un ganador. Ninguna etiqueta de test se ha utilizado.

El supervisor existente `experiments.autonomy.run` está intacto. Las37 ablaciones de bloques están completas y aceptadas por el supervisor en `matched_kernel_ablations_v5`. También está lanzado `autodesc_text_independent_v7_counts`: siete contrastes previstos de publicaciones autodescriptivas y control de longitud, individuales y con el ensemble, sin GPU. Los contratos completos de kernels (16 procedimientos), MBTI (19), autodescripciones/estilo (19), pooling fijo (9), pooling adaptativo independiente (9) y tres vistas R3 están aceptados. Son bloques independientes; no acreditan todavía los P02–P07 completos ni la consolidación híbrida final.

Los procesos v4/P01 y retrieval_v6 desaparecieron sin recibo terminal durante la interrupción de la máquina. Se conservan sus fuentes, cachés y resultados parciales. La recuperación `autonomous_c0_recovery_v5` ya aceptó P00 y completa P01; los64 contrastes de selección ya están aceptados en `retrieval_independent_v9_certificate`, con reutilización exacta de las predicciones y verificación real de9666 pares autor/selección. Los fallos de revisión/escape anteriores se conservan. El solver para más de8 ramas ya está integrado, con el mismo objetivo convexo y tolerancia KKT, sin recortar modelos. Diez tests pasan y los cinco folds de la base se recuperaron bit a bit desde caché con el reentrenamiento prohibido durante la comprobación. Las identidades de fusiones grandes incluyen sus fuentes; `tabular.py` y las claves de Grams permanecen intactos.


El emparejamiento de longitud conserva exactamente la selección original y reutiliza hashes en buckets de longitud. Coinciden los índices en2000 casos sintéticos y13 autores reales (11,571 s frente a0,036 s en esa muestra). La preparación completa de1611 autores termina en42,197 s, con55 autores donde faltan alternativas y existen controles solapados; ese hecho se conserva. El V5 se canceló durante preparación, sin predicciones ni ajuste de regresores; sus526,224 s de pared y516,03 s de CPU observados permanecen contabilizados e históricos. El V6 continúa los mismos siete procedimientos anidados. No se afirma una aceleración321x para todo el estudio.

## Resultados aceptados

Los pesos de todas las adiciones fijas se aprenden mediante cross-fitting de las ramas completamente ajustadas dentro del entrenamiento. Cada modo es un procedimiento prefijado; no se elige con los scores externos. Menor RMSE es mejor.

| MBTI | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| M1 | 30,406515 | 28,975749 | 28,998735 |
| M2 | 29,523354 | 28,860711 | 28,874933 |
| M3 | 29,092837 | 28,626698 | 28,607507 |
| M4 | 29,050631 | 28,665125 | 28,652407 |
| M5 | 29,110576 | 28,683108 | 28,673279 |
| M6 | 29,036660 | 28,657762 | 28,642552 |

La auditoría MBTI de200 muestras originales de train y400 votos LLM ya está completa y aceptada técnicamente. El consenso conservador es24% frente al umbral90%, acuerdo37,5%,125 discrepancias y152 dudosos. No es una precisión humana ni una estimación de la exactitud real del extractor. La calidad no supera el gate existente: la consolidación formal debe conservar esa exclusión/fallback, sin borrar los contrastes predictivos exploratorios ni modificar el umbral. Una mejora predictiva no valida psicológicamente esas mediciones. M1 se conserva a pesar de su RMSE individual y del resultado negativo de su adición por rasgo.

| Kernel/Late, mismas palabras+caracteres+estilo+M4 | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| F1 | 28,351288 | 28,316021 | 28,321164 |
| F2 | 28,395953 | 28,353575 | 28,368800 |
| F1-F2-selector | 28,395953 | 28,353575 | 28,368800 |
| F0-global | 28,673285 | 28,658886 | 28,632944 |
| F0-trait | 28,689588 | 28,665677 | 28,644657 |

M4 y las familias F1/F2 estaban prefijados en el plan. El selector interno F1/F2 es un procedimiento distinto y no se cambia al observar que F1 obtuvo menor score externo.

| Autodescripciones/estilo | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| autodesc_counts | 30,300852 | 28,981717 | 29,000150 |
| autodesc_presence | 30,312524 | 28,978320 | 29,002247 |
| autodesc_rates | 30,397073 | 28,975749 | 28,998893 |
| volume | 30,420592 | 28,975749 | 28,993661 |
| style_hist | 29,887577 | 28,934669 | 28,950138 |
| style-rbf | 29,489915 | 28,968640 | 29,010380 |

Persisten los experimentos de auxiliares MBTI y de textos seleccionados/emparejados, además de la integración completa P04. No se descartan estos modelos por su rendimiento aislado.

| Pooling LUAR Ridge | Individual | +base global fijo | +base por rasgo fijo | +base adaptativo interno |
|---|---:|---:|---:|---:|
| S0 | 29,321682 | 28,948272 | 28,964236 | 28,976429 |
| S1 | 30,061030 | 28,991084 | 28,994153 | 28,975749 |
| S2 | 29,382480 | 28,978209 | 28,992329 | 28,992549 |
| S3 | 29,382942 | 28,978274 | 28,992461 | 28,992461 |

R3-32 individuales aceptados: LUAR29,274135; MPNet29,822076; TFIDF palabras+caracteres29,626655. Los64 procedimientos R0/R1/R2/R3 de ambas k/vistas y complementariedades ya están aceptados. La mejor adición descriptiva del bloque, R3-128-LUAR global, obtiene28,919386 frente a28,975749 de base; su intervalo95% condicional de diferencia [−0,127389;0,015235] incluye cero. No se elige k ni modo a partir de estas OOF. El control previo Ridge C0 palabras obtiene29,174336 y se distingue de un control palabras+caracteres.


Las37 ablaciones previstas se conservan completas, incluidas todas las complementariedades. Kernel usa el selector F1/F2 prefijado; cada modo Late es un procedimiento fijo.

| Bloque retirado / familia | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| palabras / Kernel | 28,356729 | 28,330344 | 28,342612 |
| palabras / Late global | 28,719726 | 28,686748 | 28,654597 |
| palabras / Late por rasgo | 28,730515 | 28,693677 | 28,656626 |
| caracteres / Kernel | 28,382645 | 28,331765 | 28,356797 |
| caracteres / Late global | 28,672178 | 28,650722 | 28,630907 |
| caracteres / Late por rasgo | 28,672701 | 28,643689 | 28,637451 |
| estilo / Kernel | 28,351288 | 28,315295 | 28,328531 |
| estilo / Late global | 28,673285 | 28,658959 | 28,633184 |
| estilo / Late por rasgo | 28,663801 | 28,644006 | 28,642108 |
| MBTI M4 / Kernel | 28,980073 | 28,917543 | 28,927572 |
| MBTI M4 / Late global | 29,180794 | 28,982020 | 28,998930 |
| MBTI M4 / Late por rasgo | 29,211847 | 28,979041 | 28,998534 |

Retirar MBTI M4 empeora el kernel frente a su selector completo:Δ+0,584120, intervalo95% condicional [0,395840;0,774319]. Este contraste no certifica validez psicológica del extractor; su auditoría semántica separada ya falló el umbral y ese resultado debe conservarse en la integración formal. Los intervalos siguen condicionados a las OOF, sin refits ni ajuste por selección/múltiples comparaciones. Se exportan los36 contrastes pareados completos en `kernel_ablation_paired_uncertainty_v5.json`, sin convertir sus resultados en un selector externo.


Controles semánticos mean-Ridge originales:13 procedimientos aceptados en `semantic_mean_ridge_cpu_v7_certificate`. Se conserva el normalizador original basado en momentos de posts, diferente del escalado de las medias por autor de otros controles.

| Encoder / media Ridge nativa | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| big5_mpnet | 29,938203 | 28,992867 | 29,022644 |
| mpnet | 30,009588 | 28,984937 | 29,021726 |
| luar | 29,357254 | 28,931296 | 28,947563 |
| qwen3 | 29,842803 | 28,995144 | 29,015865 |

Los13 resultados y todos sus negativos se conservan. Se reconstruyeron240 predicciones de ramas completamente ajustadas para verificar40 fusiones y reproducir exactamente las OOF, sin nuevos ajustes de regresores. Los dos vetos previos por evidencia incompleta permanecen: la conciliación real demuestra que44 ajustes concurrentes pertenecían a P01; P05 mantuvo1740 y la certificación consumió1,216 segundos de CPU registrados. Los cargos globales cuadran con la suma por fases. No se declaran completadas las arquitecturas neuronales ni la integración P05.


El contraste individual completo de textos autodescriptivos obtiene29,281796 (cinco folds externos/tres internos). El bloque de siete procedimientos continúa y todavía no está aceptado nativamente; sus predicciones y recibos se exportan con `task_native_accepted=false`, sin reducir controles o complementariedades.

La reutilización exacta de conteos de esos documentos ya está activada en `autodesc_text_independent_v7_counts`. Los conteos ordenados ingenuamente producen kernels float32 distintos (hasta7,1e-5), aunque coincidan los valores TFIDF; ese intento se conserva como incompatible. El adaptador corregido guarda primeras posiciones por documento y reconstruye el orden de descubrimiento del vocabulario usando solo train. Pasan cuatro tests (cap200000 con empates, orden de train/autor vacío, mutación heldout y corrupción de caché). Las cuatro vistas completas coinciden bit a bit con los kernels originales de1030train/258validación y sus auditorías de transformaciones. La preparación terminó con código0 y se publicó su prueba firmada; las identidades de ambos procedimientos también coinciden. El V6 se detuvo explícitamente para esta optimización exacta, preservando todos sus modelos/predicciones/cachés y añadiendo conservadoramente0,678 s de trabajo en curso al consumo ya registrado. El V7 recuperó los cinco folds completos de base y autodescripciones con predicciones y recibos idénticos SHA, sin presentarlos como réplicas independientes; continúa los siete procedimientos y sus complementariedades. El ensayo ingenuo permanece rechazado como incompatible, sin alias de caché.

## Incertidumbre e interpretación

Bootstrap pareado de autores,2000 réplicas y máscaras originales: para base+F1 global, ΔRMSE−0,659728 e intervalo95% condicional [−0,843375;−0,471759]. Para F1 menos F2, intervalo [−0,115099;0,020473], que incluye cero. Para estilo HistGB global frente a base, [−0,086703;0,002680], también incluye cero.

Estos intervalos están condicionados a las OOF guardadas: no incluyen refits completos, corrección por selección adaptativa ni ajuste por múltiples comparaciones. Se registran todos los contrastes; no sustentan una afirmación confirmatoria sobre el ganador observado. Informes completos: `scientific_results_v5.csv`, `kernel_paired_uncertainty_v5.json`, `mbti_paired_uncertainty_v5.json`, `autodesc_paired_uncertainty_v5.json` y `fixed_fusion_paired_uncertainty_v5.json`, bajo `experiments/results/research_bigfive_v1/`.

## Cuestionarios y ROME

BFI-2:924 autores certificados tras reparar una colisión real del run04: los autores vacíos502/503 compartían archivo. Las claves nuevas vacías incluyen el autor; legacy solo se lee si la identidad es inequívoca. Solo se regeneró ese lote fijo de4; el resto se reutilizó. El productor05 y la certificación de reparación04_v2 están aceptados, con recibos de producción, callbacks, claves y SHA propios. El veto original y la primera certificación insuficiente permanecen intactos. El chunk06 está aceptado. La auditoría MBTI terminó; tras comprobar la salida real del proceso GPU el chunk07 fue aceptado y completó924 autores. Tras verificar que su proceso GPU terminó, se lanzó `teacher_bfi2_v5_chunk08_train_remainder`: genera y certifica los364 autores restantes de train en91 grupos fijos; después se generarán323 filas de test en paralelo con Q1. Los checkpoints08–14 anteriores se conservan sin iniciar. La continuación vigente usa dos tramos, train completo y después test, con el mismo teacher y los mismos grupos fijos de4: se reducen recargas y revisiones, guardando la procedencia completa en un sidecar firmado y cada respuesta en la evidencia compacta. El verificador ha revalidado128 respuestas reales y3356 fragmentos, rechaza mutaciones SHA/contexto/callbacks y rechaza presentar128 autores como el train completo. No se suprime ninguna muestra ni se cambia el modelo o el prompt. La auditoría usa fragmentos de train y no lee etiquetas Big Five ni textos de test. La incidencia previa del chunk03 por límite real de caracteres también se conserva. Las abstenciones null siguen siendo válidas en sus60 posiciones.

El contrato preparado vigente es [Q1_BFI2_FIRST_V9.md](Q1_BFI2_FIRST_V9.md). La CV exige las respuestas certificadas de todos los1288 autores originales de entrenamiento. Los323 autores de test continúan generándose en paralelo y siguen requeridos para la predicción Q1 final y la finalización del estudio. No se fabrican ni omiten filas de entrenamiento. Esperar features de test para empezar una CV que no las usa era una dependencia innecesaria; se retiró explícitamente antes de observar scores Q1.

Se conservan44 configuraciones BFI-2 Ridge/CatBoost raw/aggregate, con/sin LUAR, sus seis familias/controles y doce complementariedades:19 procedimientos incluyendo base. Los tests de Q1 y del solver integrado verifican las máscaras, las firmas, el rechazo de cobertura de entrenamiento parcial, la reutilización exacta y la igualdad bit a bit de CV con features de test ausentes o extremas. Los contratos preparados anteriores nunca se iniciaron y se conservan. V7 añadió la comprobación inequívoca de caché vacía; V8 exportó los resultados de la verificación existente al JSON del revisor nativo. V9 comprueba realmente las60 fusiones a partir de360 predicciones de ramas completamente ajustadas, recalcula los mismos pesos solo sobre train y reproduce sus OOF sin nuevos ajustes de regresores. Registra el ledger compartido sin atribuir a Q1 los cargos de otros trabajos. Pasan cinco tests de Q1 y tres de la prueba de fusión, incluyendo rechazo de calibraciones/predicciones alteradas. No cambian los19 procedimientos ni los44 candidatos.

ROME sigue sin implementarse: primero debe aceptarse la comparación predictiva real Ridge/CatBoost y sus complementariedades. Los inventarios ROME-MBTI60/IPIP50, los26 controles neuronales y la consolidación/evaluación final permanecen en el alcance. No se equiparan preparaciones o chunks con esos experimentos.

Las160 primeras respuestas tienen81 vectores diferentes entre159 autores con texto y sesgo hacia extremos; es un diagnóstico sin etiquetas, no validación psicológica. No se cambia el teacher por sus resultados externos.

## Protocolo, recursos y trazabilidad

Se mantienen cinco folds externos originales, tres internos,6404 etiquetas observadas y36 ausentes, incluyendo ceros válidos. Selección de características, hiperparámetros, arquitecturas, componentes y pesos exclusivamente interna. Cada transformación se ajusta solo en su entrenamiento. No se optimiza con OOF externas ni se accede a etiquetas de test. Las decisiones adaptativas se registran como exploratorias.

No hay dependencia humana ni gasto económico. La auditoría del corpus conserva376 muestras y752 votos LLM: acuerdo86,44%,51 discrepancias y217 casos dudosos; consenso de restauración53%<95%, por lo que continúa C0. No se presenta como validación humana; revisión humana posterior opcional.

Se reutilizan embeddings y momentos verificados. El batching SDPA4 redujo el tiempo observado del benchmark4,26x; el decoder incremental no mejoró y se conserva como negativo. Reutilización por claves exactas, namespaces privados de escritura y enlaces solo a archivos completos:3258 nuevos de bloques/Grams/fits hacia el core y3467 hacia el job de kernels, además de422 del pooling fijo. Nunca se comparten temporales ni se sobrescriben destinos.

El contador de ajustes y tokens locales es telemetría; no se aplica el límite arbitrario de25.000. El consumo real se conserva en `usage.json`, sin reiniciar fecha ni cuotas acumuladas. Las asignaciones locales se revisan autónomamente según mediciones sin cambiar el evaluador. Supervisor original intacto.

Fuentes y decisiones: `revisions/20261210_compute_budget_v4/`; política vigente: [SCIENTIFIC_AUTONOMY.md](SCIENTIFIC_AUTONOMY.md). Estado previo completo, conservado antes de consolidar este documento: [historial](revisions/20261210_compute_budget_v4/status_consolidation/EXECUTION_STATUS_before.md). Todos los contratos, vetos y snapshots anteriores se conservan.
