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

Run activo: `experiments/results/research_bigfive_v1/autonomous_A_v3_flat/`.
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

La corrección técnica v3.1 sustituye la composición recursiva por un pool plano de procedimientos. La regresión atraviesa siete fases sin acumular niveles de CV. El primer run A quedó detenido con su recibo de interrupción, sin scores externos; el run activo es `autonomous_A_v3_flat`. Se conservan cachés y el consumo de ambos. [Cadena de hashes de la corrección](revisions/20261210_llm_audit_v3/flat_composition_correction.json).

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

## Preflight técnico de cuestionarios en curso

La investigación numérica sigue detenida. Se ejecuta únicamente el piloto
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
