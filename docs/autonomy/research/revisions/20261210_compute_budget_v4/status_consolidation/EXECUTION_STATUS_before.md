# Investigación v4 en ejecución — consumo real

El usuario retiró expresamente la cota arbitraria de 25.000 ajustes. El
supervisor original ejecuta `autonomous_compute_v4_entry`, con las cotas reales
y el consumo acumulado originales. El contador de ajustes y tokens locales
es telemetría; memoria, tiempo CPU/GPU, disco, contexto/salida por llamada
y protección del test siguen limitados. Se conservan todos los contratos
y vetos anteriores como historial, sin aplicar su veto numérico a v4.

P00 fue aceptado con tests de leakage, los hashes originales de folds y
máscaras, cotas reales y memoria medida. Ya hay informes nested completos
de base, S0, S1, S2 y S3; continúan las cuatro adiciones al ensemble.
El informe descriptivo de base/palabras previamente completas fue aceptado
en `autonomous_compute_v4/existing_nested_metrics.json`. Los informes nuevos
están en `autonomous_compute_v4_entry/reports/`.

| Experimento | RMSE medio por rasgo |
|---|---:|
| Ensemble base | 28,975749 |
| Ridge palabras C0 (predicción anterior evaluada ahora) | 29,174336 |
| LUAR S0 Ridge | 29,321682 |
| LUAR S1 Ridge | 30,061030 |
| LUAR S2 Ridge | 29,382480 |
| LUAR S3 Ridge | 29,382942 |

Son métricas externas descriptivas de procedimientos anidados; no seleccionan
configuraciones ni pesos, y la adaptación futura se identifica como exploratoria.
Los resultados negativos se conservan y la complementariedad se evalúa dentro
de cada entrenamiento. No hay nuevas etiquetas de test accesibles.

La optimización comparte Grams por contexto/representación y resuelve las
alphas Ridge juntas. La regresión numérica coincide con la versión anterior
hasta 1e-8 con máscaras y selección interna. Se reutilizan calibraciones
originales solo con claves exactas y cuerpo numérico archivado equivalente.

En GPU se comparan batches 1/2/4 con SDPA, padding izquierdo y gramática
original. El primer batch4 tardó 43,19 s para cuatro prompts frente a 183,96 s
del piloto (4,26x), con 6.572.474.368 bytes de reserva máxima. Hubo diferencias
en respuestas respecto al backend antiguo: se conservan y no se presume
compatibilidad bit a bit. El ejecutor incremental de la misma
gramática se validó token a token en nueve trayectorias sintéticas completas,
pero no mejoró el tiempo (43,95 s frente a 43,19 s por cuatro prompts) y
no se promovió. Las cuatro salidas coincidieron con el ejecutor estándar.
Los dos benchmarks conservan sus vetos nativos por evidencia resumida
insuficiente; no hubo fallos de ejecución ni se detuvo la rama científica.
La rama CPU no depende de la aceptación de esta medición de inferencia.

Plan activo: [AUTONOMOUS_COMPUTE_V4_ENTRY.md](AUTONOMOUS_COMPUTE_V4_ENTRY.md).
Trazabilidad: `revisions/20261210_compute_budget_v4/`.


Resultados adicionales aceptados: selección R3 de32 posts (LUAR29,274135;
MPNet29,822076; TFIDF palabras+caracteres29,626655). Los controles exactamente
emparejados y todas sus complementariedades siguen planificados.

Los ocho contrastes de fusión con modos fijados fueron aceptados, con pesos
aprendidos únicamente mediante cross-fitting del entrenamiento:

| Adición | Global | Por rasgo |
|---|---:|---:|
| S0 | 28,948272 | 28,964236 |
| S1 | 28,991084 | 28,994153 |
| S2 | 28,978209 | 28,992329 |
| S3 | 28,978274 | 28,992461 |

Para S0 global, diferencia frente a base −0,027478; intervalo95% por bootstrap
pareado de autores [−0,093625;0,044853], con2000 réplicas y máscaras originales.
Es incertidumbre descriptiva condicionada a estas OOF, sin refit completo,
corrección por selección adaptativa ni conclusión confirmatoria. No demuestra
una mejora y no se selecciona un modo a partir de estos resultados. Todos
los contrastes, incluidos negativos, están en `fixed_fusion_paired_uncertainty_v5.json`.
El procedimiento adaptativo original continúa por separado.

BFI-2:160 autores aceptados en dos chunks; tercer chunk de hasta256 nuevos
autores en ejecución con el mismo backend SDPA batch4 y procedencia íntegra.
El objetivo sigue siendo1611 autores; los chunks no reducen cobertura ni
sustituyen una comparación predictiva. Ridge/CatBoost se ejecutarán antes
de implementar ROME, con selección de forma/hiperparámetros solo interna.


El supervisor ya aceptó las nueve comparaciones del bloque independiente P06,
incluidas las cuatro fusiones adaptativas. RMSE medio de base+S0/S1/S2/S3
adaptativo:28,976429 /28,975749 /28,992549 /28,992461. La aceptación corresponde
a estos contrastes, no al P06 completo con MLP e híbrido consolidado. El core
continúa en P01.

También están aceptados los19 contrastes independientes MBTI de C0:

| Representación | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| M1 | 30,406515 | 28,975749 | 28,998735 |
| M2 | 29,523354 | 28,860711 | 28,874933 |
| M3 | 29,092837 | 28,626698 | 28,607507 |
| M4 | 29,050631 | 28,665125 | 28,652407 |
| M5 | 29,110576 | 28,683108 | 28,673279 |
| M6 | 29,036660 | 28,657762 | 28,642552 |

Estos contrastes muestran por qué se conserva una representación con RMSE
individual débil. Para M3 por rasgo, diferencia frente a base −0,368242 e
intervalo95% condicional de bootstrap pareado [−0,515845;−0,216758]. No es
incertidumbre de refit completo, no corrige12 comparaciones ni la adaptación
de la investigación, y no selecciona un ganador externo. La precisión
semántica de la extracción MBTI sigue bajo la auditoría separada del core;
estos resultados no validan psicológicamente la representación.

Kernel/Late Fusion emparejada está en ejecución en `matched_kernel_late_v5`
con las mismas palabras, caracteres, estilo y M4 predefinido en el plan
original. Se mantienen F1, F2, selector interno, ambos modos de Late Fusion
y todas sus complementariedades. Sin nuevas representaciones ni embeddings.

El código Q1 BFI-2 y su contrato están preparados en `Q1_BFI2_FIRST_V5.md`.
Tres pruebas verifican equivalencia numérica y reutilización del modelo fijo,
invalidez del caché al cambiar máscaras/targets/features/scopes, rechazo de
respuestas/procedencia incompatibles y rechazo de cobertura parcial. Q1 no
se inicia hasta disponer de los1611 autores aceptados, y ROME sigue sin
implementarse hasta aceptar la comparación real Ridge/CatBoost completa.


Actualización de la ejecución: el controlador v4 recibió STOP técnico para
una transición de código; su worker P01 permanece activo y conserva su recibo.
No se ha detenido ese entrenamiento ni los contratos de kernels/teacher.
El mezclador actual admite como máximo8 ramas y el pool plano previsto
las supera; `bigfive/_simplex_large.py` conserva el mismo problema convexo
sin recortar modelos, pasa3 tests y90 escenarios degenerados hasta100 ramas.
Todavía no está conectado a `bigfive/fusion.py`, que sigue congelado e intacto.
La integración se hará con fuentes previas archivadas y contrato nuevo tras
terminar los workers afectados. No es un gate ni supervisor nuevo.

Kernel/Late: experimentos individuales completos, bloque todavía en curso:

| Procedimiento predefinido | RMSE medio |
|---|---:|
| F1 kernel lineal | 28,351288 |
| F2 estilo RBF | 28,395953 |
| Selector interno F1/F2 | 28,395953 |
| F0 Late global fijo | 28,673285 |
| F0 Late por rasgo fijo | 28,689588 |

La menor cifra observada es un contraste descriptivo. El selector interno
es un procedimiento distinto y no se cambia por observar que F1 obtuvo
mejor score externo. Las diez complementariedades del bloque continúan.

Los19 contrastes independientes de autodescripciones/estilo están aceptados:

| Característica | Individual | +base global | +base por rasgo |
|---|---:|---:|---:|
| Log-conteos | 30,300852 | 28,981717 | 29,000150 |
| Presencia | 30,312524 | 28,978320 | 29,002247 |
| Tasas | 30,397073 | 28,975749 | 28,998893 |
| Volumen | 30,420592 | 28,975749 | 28,993661 |
| Estilo HistGB | 29,887577 | 28,934669 | 28,950138 |
| Estilo RBF | 29,489915 | 28,968640 | 29,010380 |

La mejora puntual de estilo HistGB global tiene intervalo condicional
[−0,086703;0,002680] frente a base e incluye cero. No hay conclusión
confirmatoria; quedan todos los negativos. Auditorías semánticas, auxiliares
MBTI y textos seleccionados/emparejados siguen en el alcance completo.

El cargador Q1 verificó las160 respuestas aceptadas reales contra firmas,
procedencia y contextos; ninguna etiqueta ni regresor participó. Hay81 vectores
distintos entre159 autores con texto y sesgo hacia extremos (6833 respuestas5
y1458 respuestas1 de9540 respuestas). No es validación psicológica ni causa
de reducir cobertura. El autor sin texto conserva sus60 abstenciones.

Tabla de todos los informes completos con aceptación de tarea explícita:
`experiments/results/research_bigfive_v1/scientific_results_v5.csv`. Repeticiones
de la base son controles de distintos contratos, no modelos nuevos adicionales.


Primeras complementariedades de kernels completas (bloque todavía en curso):
F1+base global28,316021 y por rasgo28,321164. No se elige un modo por estos
scores. Incertidumbres condicionales y contraste F1/F2 en
`kernel_paired_uncertainty_v5.json`; no son prueba confirmatoria de un
ganador adaptativo. El selector interno F1/F2 sigue siendo28,395953.

---

# Historial previo a la autorización v4

# Investigación autónoma v3 — estado del 10/12/2026

**Parada técnica presupuestaria. P00 aceptado; P01 parcial y sin aprobación de fase.**
No se requiere intervención humana ni otra autorización para las fases aprobadas.
Este estado es una instantánea; consultar el estado nativo para el progreso actual.

## Auditoría automática del corpus

Las mismas 376 muestras originales recibieron 752 revisiones reales: una por
Qwen3-1.7B y otra por Qwen2.5-1.5B-Instruct, con revisiones fijadas, prompts
separados y contextos sin etiquetas, identidad real o respuestas del otro modelo.
No se presentan como validación humana. Compartir familia puede correlacionar
sus errores; independencia de contexto no prueba independencia estadística.

- Acuerdo conjunto: 86,44 %; 51 discrepancias y 217 casos dudosos.
- Acuerdo en apoyo: 88,56 %, kappa 0,0935; revelación Big Five: 97,61 %, kappa
  −0,0048; incertidumbre: 83,78 %, kappa 0,1560. Son medidas de acuerdo, no exactitud.
- En las 200 propuestas de restauración, consenso conservador 53 % < 95 %:
  **C1 excluido; continúa C0**, sin arbitraje humano ni ajuste del umbral.
- Se conservan todos los votos, confianza declarada, razones y casos dudosos.
  La confianza del modelo no es una probabilidad calibrada.

El primer recibo fue vetado por evidencia explícita insuficiente. Se conserva
ese veto. Un contrato posterior certificó exhaustivamente las 752 respuestas,
los callbacks reales, prompts, hashes y controles negativos; fue aceptado sin
regenerar ninguna revisión. Los fallos de generación anteriores también permanecen.

Artefactos locales:

- `experiments/results/research_bigfive_v1/corpus_audit_v3/annotations.csv`
- `experiments/results/research_bigfive_v1/corpus_audit_v3/audit.json`
- `experiments/results/research_bigfive_v1/corpus_audit_v3/comparison_summary.json`
- `experiments/results/research_bigfive_v1/corpus_audit_v3/doubtful_cases.json`
- `experiments/results/research_bigfive_v1/corpus_audit_certificate_v3/audit_certificate.json`

La revisión humana posterior es **opcional y no bloqueante** para P01/P02/P04/
P08/P09a. La [política vigente](AUDIT_POLICY.md) explica los fallbacks conservadores.
Los templates humanos originales se conservan como artefactos históricos.

## Integración y ejecución

[AUTONOMOUS_PLAN_A_FLAT.md](AUTONOMOUS_PLAN_A_FLAT.md) contiene diez tareas reales P00…P09a,
con comandos, verificadores, dependencias, límites y recibos del supervisor.
`experiments/research/pipeline.py` conecta corpus, MBTI, Kernel/Late Fusion,
características adicionales, híbrido de cuatro encoders/16 arquitecturas,
pooling LUAR, selección de posts, evidencias LLM y los 77 candidatos Q1.
La composición simultánea conserva componentes débiles, adiciones y ablaciones
reajustadas. Se reutilizan cachés nativas solo con sus firmas de contexto.

P00 pasó **40 pruebas sintéticas**, incluidas mutaciones de etiquetas externas,
aislación de transformaciones, fusión completa y un despacho sintético de fase
con cinco folds, máscaras y reanudación. Se verificaron otra vez las matrices de
embeddings y las cinco calibraciones originales. Son comprobaciones técnicas;
no implican que las fases predictivas estén terminadas.

La comparación real Ridge/CatBoost todavía no ha terminado. Q2/Q3 permanecen
sin implementar hasta un Q1 válido aceptado. Su implementación posterior ya está
autorizada; no requiere intervención humana. Un fallo de calidad obligatorio o
un presupuesto agotado detiene el estudio y se informa como parcial.

Run científico detenido: `experiments/results/research_bigfive_v1/autonomous_A_v3_flat/`.
El supervisor no se ha modificado ni sustituido. Para consultar, sin entrenar:

```sh
.venv/bin/python -m experiments.autonomy.run status \
  --output experiments/results/research_bigfive_v1/autonomous_A_v3_flat
.venv/bin/python -m experiments.research.verify remaining \
  --study experiments/results/research_bigfive_v1
```

## Protocolo y trazabilidad

Los cinco folds originales, 6.404 etiquetas observadas/36 ausentes, máscaras,
CV interna de tres folds y ajuste exclusivo en train permanecen intactos.
No se utilizan OOF externos para elegir modelos/pesos ni etiquetas test para
ninguna generación, ajuste o evaluación. Las métricas externas siguen selladas.
No se han regenerado embeddings de posts. Todos los resultados son exploratorios.

La [enmienda y hashes antes/después](revisions/20261210_llm_audit_v3/change.json)
preserva la versión previa. Los contratos anteriores conservan sus estados y
snapshots. Los presupuestos globales y su fecha inicial no se reinician; la
inferencia de auditoría se descuenta de P08 y del total existente. El saldo es
el del ledger vivo, no el saldo de un contrato anterior.

[Auditoría de la reanudación](../../audits/research_execution_autonomous_v3_20261210.json).

La corrección técnica v3.1 sustituye la composición recursiva por un pool plano de procedimientos. La regresión atraviesa siete fases sin acumular niveles de CV. El primer run A quedó detenido con su recibo de interrupción, sin scores externos; el reemplazo fue `autonomous_A_v3_flat`, actualmente detenido. Se conservan cachés y el consumo de ambos. [Cadena de hashes de la corrección](revisions/20261210_llm_audit_v3/flat_composition_correction.json).

## Parada de viabilidad del contrato v3.1

El recuento ejecutable con las clases reales de CV y datos sintéticos demostró
un mínimo de **42.120 ajustes nuevos** solo para F1, F2 y su selector con sus
contrastes individuales/complementarios de P03. Excluye la base, los refits
seleccionados, F0, las ablaciones y la fusión conjunta: supera incluso el límite
global inicial de 25.000. El gate `fit_budget_gate_v3` verificó el informe y
Codex emitió `decision=stop`. La comprobación de viabilidad inicial había omitido
este crecimiento de ajustes; este recibo corrige esa carencia.

El run `autonomous_A_v3_flat` está detenido y su proceso científico terminó con
recibo de interrupción. Los resultados completos disponibles siguen sellados;
no se completó P01 ni Q1 y no se implementó ROME. Las cachés y el consumo de
ambos intentos se conservan; se ha añadido al ledger el tiempo CPU de P01 que
no cubrían los contadores por fit, incluido el trabajo interrumpido.

El seguimiento del objetivo permanece activo para estudiar si la calibración
por candidatos fijos ya contemplada puede cumplir **todas** las garantías de
meta-validación y el presupuesto. No se autoriza medir promoción sobre las
filas que ajustaron pesos, reducir folds/cobertura, cambiar umbrales, elevar
el límite de ajustes ni publicar scores para desbloquear la ejecución.

Pruebas: `experiments/results/research_bigfive_v1/feasibility/kernel_fit_lower_bound.json`,
`fit_budget_gate_v3/attempts/fit-budget-gate-01/analysis.json` y
`feasibility/cpu_interruption_accounting.json`.

## Preflight técnico de cuestionarios — registro histórico

La investigación numérica sigue detenida. Se ejecutó únicamente el piloto
prerregistrado de 32 autores train, sin etiquetas, sin autores test y sin
entrenar Ridge, CatBoost o ROME. El primer piloto falló antes de generar
respuestas: Transformers 5 devolvía BatchEncoding y el empaquetador contaba
dos campos en lugar de tokens. Se conserva el veto y se corrigió la cuenta
con dos regresiones, incluida la igualdad con la longitud tensorial real del
generador para los tres inventarios y el retry. Modelo, prompts y límites
2.048/4.096/1.024 permanecen iguales.

Run técnico: `questionnaire_resource_pilot_v3_corrected`. Sus respuestas se
guardan con las firmas originales para reutilización compatible; no aceptan
Q1 ni constituyen validación psicológica. Los 50 ítems IPIP se codificaron una
vez con MPNet; no se han regenerado embeddings de posts.

El diseño abstracto de calibración fija conserva 3 subfolds para promoción
y 3 para calibración. El recuento incluye el refit final sobre todo train
y encuentra 72 contextos de fit por candidato: las proyecciones optimistas
siguen sin certificar viabilidad bajo 25.000. No se mide promoción en filas
que ajustaron pesos, no se redefine la unidad de ajuste ni se reducen
experimentos. Ver `feasibility/fixed_candidate_scope_costs.json`.

## Propagación de calidad P02 → P04 corregida

La construcción de A4 ignoraba la exclusión de la fuente MBTI. Ahora requiere
el recibo de P02 aceptado por el supervisor y el hash de su auditoría LLM.
Si la fuente está excluida, no se construyen el auxiliar ni los controles
explícito/ambos; si está admitida, el verificador exige los tres contrastes
individuales y los tres añadidos al ensemble. No acepta una decisión ausente
por defecto ni una auditoría modificada. Seis tests específicos y los dos
tests de integración pasan. El cambio está firmado en
`revisions/20261210_llm_audit_v3/p04_quality_dependency/change.json`.
No cambió el núcleo de los kernels ni los umbrales, y el entrenamiento
numérico continúa detenido. Las fuentes del piloto activo siguen congeladas
y verificadas, pues este no usa los builders numéricos modificados.

## Contabilidad del auxiliar MBTI

Cada ajuste Ridge auxiliar con observaciones descuenta ahora presupuesto antes
de entrenar. Las cuatro ramas del crossfit completo descuentan los 160 ajustes
de eje correspondientes cuando todas las máscaras están observadas. Las máscaras
sin observaciones no entrenan ni descuentan. El builder propaga el mismo ledger
y las pruebas comprueban que el agotamiento impide el siguiente fit. Pasaron
14 pruebas afectadas y se verificó la integridad del piloto activo. La corrección
no cambia límites ni habilita reanudar la investigación numérica.
Hashes: `revisions/20261210_llm_audit_v3/auxiliary_budget_metering/change.json`.

## Veto presupuestario propagado al despachador

El despachador y el verificador comprueban ahora el veto nativo existente
antes de cargar el dataset o construir modelos. Un directorio nuevo de run
no elimina la parada. Se comprueban el hash del informe en el manifiesto
histórico, las sumas del límite inferior, el recibo y la decisión nativa;
evidencia incompleta o alterada impide continuar. Pasaron 12 pruebas de gate,
integración y dependencias de calidad; la evidencia real también fue rechazada
correctamente. Esto propaga un veto conocido: no certifica la viabilidad de
otro algoritmo ni proporciona un bypass. El piloto técnico no se modifica.
Hashes: `revisions/20261210_llm_audit_v3/native_budget_stop_propagation/change.json`.

## Integración aceptada por el supervisor existente

`integration_certificate_evidence_v3` terminó con decisión `continue`,
exclusivamente técnica: 18 pruebas nombradas, 160 ajustes auxiliares medidos
con todas las máscaras observadas, cero estimadores creados tras agotar el
límite, cero llamadas al constructor Study en P00/P01/P09a/P10 vetados y
cero llamadas al cargador de datos del verificador. El recibo incluye hashes
del manifiesto, estado, cota, recibo y análisis del veto nativo.

El primer certificado se conserva como `blocked` por evidencia explícita
insuficiente; no fallaron los tests. El contrato corregido adjunta las
mediciones reales sin cambiar las condiciones. No hay autorización numérica
ni aceptación científica, y el veto presupuestario sigue vigente. El piloto
continúa independiente y sus fuentes congeladas permanecen intactas.
Recibo aceptado: `experiments/results/research_bigfive_v1/`
`integration_certificate_evidence_v3/integration.json`.

## Cierre técnico: piloto completo y contrato bloqueado

El supervisor aceptó `questionnaire_pilot_inline_certificate_v3`: 96 salidas
existentes de 32 autores train, tres inventarios, nueve archivos del modelo
fijado, 585 registros de fragmentos con cuerpo/offset/autor comprobados,
96 entradas recalculadas y seis controles negativos del parser. Ninguna
respuesta se regeneró. Los dos vetos previos por evidencia insuficiente
se conservan con sus fuentes y recibos.

Máximos comprobados: 2.048 tokens de posts, 4.044 de entrada, 903 de salida,
un intento por salida y al menos 352 callbacks por salida. Hubo un autor
sin publicaciones admisibles: sus tres cuestionarios se abstienen. Esto
certifica formato, procedencia y costes; no calidad psicológica ni Q1.

Consumo del piloto: 337.833 tokens de entrada, 78.068 de salida y 4.167,55 s
monotónicos de llamadas con el modelo cargado en GPU. El ledger acumula
1,16293 horas de trabajo GPU de P09, incluido el intento fallido previo;
no se midió tiempo activo de kernels CUDA. Proyección para 1.611 autores:
17,01 M de entrada frente a 16 M de cota, 3,93 M de salida frente a 4 M
y 58,28 h de generación frente a 16 h de P09a/24 h de P09 total. Son
estimaciones de la muestra, no cotas inferiores garantizadas.

El motivo de parada demostrado sigue siendo el contrato numérico actual:
solo el subconjunto obligatorio de P03 necesita 42.120 ajustes nuevos,
por encima de 25.000 iniciales y de los 22.783 restantes. Se consumieron
2.217 ajustes; no se afirma que el presupuesto esté agotado. El diseño
alternativo de calibración fija no tiene certificado viable de estudio
completo; sus proyecciones condicionales tampoco autorizan reanudar.

No quedan procesos de investigación en ejecución ni dependencias humanas.
P01 sigue parcial; P02–P10, Q1 y ROME no están aceptados/completados.
Los scores externos siguen sellados, el test sin etiquetas, y los folds,
máscaras, presupuestos y criterios de promoción no cambian. Estado: bloqueo
técnico bajo el contrato actual; no investigación terminada.

Evidencias: `questionnaire_pilot_inline_certificate_v3/pilot_certificate.json`,
`fit_budget_gate_v3/`, `feasibility/incomplete_completion_audit.json` y
`docs/autonomy/research/revisions/20261210_llm_audit_v3/final_technical_stop/`.
