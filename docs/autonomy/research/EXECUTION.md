# Operación autónoma v3 — 10/12/2026

La autorización de ejecución y de auditoría LLM ya está recibida. El contrato
vigente es [AUTONOMOUS_PLAN_A_FLAT.md](AUTONOMOUS_PLAN_A_FLAT.md). Usa exclusivamente el
supervisor existente. No solicita revisiones ni aprobaciones humanas. La
arquitectura ROME se materializa después de Q1, como exige su dependencia.

La especificación inicial se conserva abajo como contexto histórico; las
indicaciones antiguas de no ejecutar y las dependencias humanas quedan
sustituidas por la enmienda v3 y su contrato operativo.

---

# Materialización y ejecución con el supervisor existente

Este archivo es una especificación de implementación y operación. **No ejecutar
ahora** los comandos de entrenamiento, validación costosa ni el supervisor.
El plan científico completo está en [RESEARCH_PLAN.md](../RESEARCH_PLAN.md).

## Qué está listo y qué falta

`PHASES.json` es la matriz de trabajo legible por máquina, no otro controlador.
Cada fase tiene dependencias, candidatos, presupuesto, aceptación, evidencia y
estado de implementación. `command_binding` y `verify_binding` nulos significan
que falta implementar/vincular un experimento real. No significan «saltar».
El bloque `autonomy` del plan sigue deshabilitado y sin tareas lanzables para
impedir que cambiar un booleano arranque una investigación incompleta.

La preparación científica está completa. **La ejecución integral todavía
requiere los métodos y verificadores señalados**, además de cerrar recursos y
fuentes. Los [prompts y generador](PROMPTS.md) ya están fijados; falta comprobar
su backend y viabilidad. No se inventan CLIs para código inexistente. Esto es una dependencia
técnica del estudio, no una petición de permiso adicional para redactar el plan.

| Trabajo | Reutilizar | Materializar antes del run firmado |
| --- | --- | --- |
| P00 | `dataset`, validación de embeddings, pruebas existentes, auditorías y manifiestos | Inventario exhaustivo de compatibilidad; lector limitado de objetivos; verificador conjunto y medición de recursos. |
| P01 | Reglas de preprocesado, exclusiones v2/v3, `result_flags`, normalización y conteos | Constructor C1 versionado, auditoría sin etiquetas, selección de corpus como parte del pipeline y verifier. |
| P02 | `manual_features`, Ridge, máscaras, CV | Extractores MBTI auditados, IDs/máscaras de observación, crossfit y verifier. |
| P03 | Ridge dual de `models.py`, kernels léxicos locales y solver de `fusion.py` | Kernel multibloque/RBF con fit local, equivalencia lineal, selector completo KF/LF y verifier. |
| P04 | CatBoost/Ridge/estilo históricos, patrones recibidos | Autodescripciones controladas, TF-IDF selectivo, auxiliar MBTI anidado y verifier. |
| P05 | `Trainer`, `semantic_fold`, diseños de candidatos fijos, calibraciones compatibles | Crossfit del procedimiento compuesto con selección por encoder; adaptar cachés por contexto, sin imprimir scores externos. |
| P06 | `BagStore`, `means.npy`, `seconds.npy`, Ridge/MLP | Features sigma/media+sigma, integración con motor y verifier de momentos. |
| P07 | Índices/cuerpos, embeddings MPNet/LUAR, patrones | Retrieval por ítem, controles de presupuesto, selectors fold-local y verifier. |
| P08 | Almacenamiento versionado y supervisor | Backend instruct local fijado, prompts, extracción/JSON/citas, caché y quality gate. |
| P09a | Ridge/CatBoost, masks, posts y supervisor existentes | Cuestionarios MBTI-60/IPIP-50/BFI-2-60, generación libre de etiquetas y comparación simple antes de implementar el MoE. |
| P09b | Motor, embeddings y recibo sellado P09a | Después de P09a: destilación, MoE denso, cinco salidas de regresión, pérdida multitarea, priors y gates. |
| P10 | Métricas/bootstrap/ablaciones e informes existentes | Agregador del estudio, sellado antes de scores, informe completo y export de un único modelo final. |

No introducir un framework de experimentos, scheduler, servidor, base de datos,
segundo supervisor ni agente que cambie variantes durante el run. Los módulos
nuevos serán métodos científicos y verificadores; el ciclo de vida seguirá
exclusivamente en `experiments.autonomy.run`. No modificar `run.py` para aceptar
una métrica mejor sin las pruebas requeridas.

## Reutilización: contratos y límites

1. Embeddings fijos por post: comprobar revisión de encoder, hash de texto/ID,
   independencia por publicación, orden, split, dimensión, dtype, finitud, done
   completo y manifiesto. En C1, reutilizar por ID/cuerpo coincidente, nunca
   atribuir vectores C0 a posts nuevos. No codificar posts nuevos en esta versión.
2. Momentos por autor: requieren exactamente el conjunto de posts y pesos del
   pooling. Momentos C0 completos no representan la selección de P07; recalcular
   solo agregados desde memmap, no inferir encoders.
3. Conteos sin filtrar: columnas indexadas globalmente pueden reutilizarse si
   contienen solo conteos deterministas; verificar que selección de vocabulario,
   frecuencia, top-features e IDF se reaprenden con el train del fit. Comparar
   contra vectorizador ajustado desde cero en sintético. No recortar TF-IDF
   ajustado globalmente y llamarlo inductivo.
4. Predicciones/calibraciones/modelos: comprobar train/valid/early stop y toda la
   ascendencia del pipeline; hash de objetivos del fit, máscaras, candidatos,
   protocolo, versiones y metadatos de selección. Una coincidencia de autores
   finales no basta si un auxiliar vio el heldout. Reusar solo el contexto probado.
5. Alejandro: kernels/OOF/agregados BGE del bruto solo para auditoría. Sus
   características sin ajustar tampoco entran hasta probar IDs/corpus/extracción.
   Mantener los originales intactos. Fuente ausente ⇒ no reproducción exacta.
6. Caché: firma debe incluir corpus/IDs/cuerpos, contexto de exclusión, máscara,
   código, parámetros, semilla, versiones y ascendencia. Separar representación
   determinista de ajuste entrenable. Una firma distinta invalida reutilización,
   no autoriza sobrescribir el artefacto previo.

## Comandos existentes comprobados estáticamente

Son referencias para el futuro binding, **no una orden de ejecutarlos ahora**.
No se han lanzado en esta preparación. Las suites con datos sintéticos pueden
usarse al implementar los métodos; las de autonomía invocan procesos de prueba.

```sh
.venv/bin/python -m unittest discover -s tests -p test_semantic_mil.py -v
.venv/bin/python -m unittest discover -s tests -p test_joint_fusion.py -v
.venv/bin/python -m unittest discover -s tests -p test_autonomy.py -v
```

Funciones existentes que permiten adaptadores explícitos, sin relanzar suites:

```python
from experiments.semantic_mil.engine import dataset, load_protocol, Trainer, semantic_fold
from experiments.semantic_mil.analysis import validate_embeddings
from experiments.semantic_mil.report import ExistingEnsemble
from experiments.joint_fusion.run import checked_calibration
from bigfive.mil import BagStore
from bigfive.fusion import fit_convex_fusion, simplex_least_squares
```

Confirmar los nombres al materializar contra los archivos firmados; no ejecutar
imports de `comun.py` de Alejandro: carga datos al importar. La suite semántica
completa `python -m experiments.semantic_mil.run --worker --output ...` existe,
pero entrena las 16 combinaciones y calcula métricas externas/test; **no** es el
binding de P02…P09 ni debe relanzarse para suplir un método ausente.
`python -m experiments.joint_fusion.run` también existe, pero evalúa sus 68
variantes históricas; no implementa por sí solo un selector de fusión nuevo.

## Secuencia de materialización

1. Implementar métodos/verificadores del contrato A (P00…P08 + P09a), verificar
   fuentes/modelo/prompts y auditoría LLM doble pendiente (revisión humana posterior opcional). **No implementar Q2/Q3
   antes de completar la comparación P09a.** Después, con sus recibos y sin scores
   externos, implementar P09b y firmar el contrato B (P09b + P10). Implementación y cierre técnico
   preceden al contrato que los usa; ningún worker editará código protegido.
2. Resolver cada binding de PHASES.json a listas argv reales. Cada trabajo debe
   esperar en primer plano, tener salida nueva/idempotente o checkpoint firmado,
   y producir el recibo JSON especificado. El verifier comprueba evidencia real,
   no declara éxito por existir un archivo o por returncode=0 del entrenador.
3. Congelar el grafo exacto de fits y sus semillas antes de entrenar; contar
   candidatos, subfolds, controles, refits y réplicas, incluidos los necesarios
   para evaluación honesta de la promoción interna. Cota de seguridad: 25.000
   fits totales, sin contar representaciones deterministas. No truncar la rejilla
   si se supera: nuevo plan antes de ejecutar. Cachear fits idénticos firmados.
4. Definir los comandos de las doce tareas de fase entre A y B; en el contrato
   nativo usar **solo** `id`, `criterion`, `command`, `verify`, `evidence`,
   `timeout`, `attempts`. Las dependencias se expresan mediante orden secuencial
   y comprobación de recibos en `verify`; el supervisor no tiene scheduler DAG.
5. Timeout por comando: reservar hasta 90 % del wall de fase al trabajo y 10 % al
   verifier. Acumular tiempo real de ambos/reintentos en el recibo. Límites CPU,
   GPU, RAM, VRAM, disco y tokens los debe hacer cumplir el código del experimento
   antes/durante el fit; el supervisor actual solo impone timeouts, tiempo total
   y llamadas/reintentos. No atribuirle enforcement que no implementa.
6. Para doce tareas × dos intentos × dos revisiones, máximo 48 revisiones,
   dentro de la reserva 64. Si se divide en más tareas, máximo 16 con esos
   límites; fijar otra cota antes de habilitar si se necesita más granularidad.
   Una fase incompleta por timeout no se acepta. El reintento reanuda el mismo
   trabajo/candidatos; no cambia metodología, cobertura ni parámetros.
7. Copiar el contrato a una versión habilitada, nueva y con tareas reales.
   Incluir fuentes nuevas/verificadores/tests, plan/matriz, reglas, corpus
   versionados y manifiestos de artefactos en `protected`. Proteger también
   el inventario de compatibilidad y las copias de fuente externa admitidas.
   El supervisor exige que los patrones existan al inicializar. Los hashes
   reales de matrices grandes se verifican en gates, no solo el hash del manifiesto.
8. Solo tras una instrucción futura de iniciar, crear el run nuevo. No editar
   contrato ni código mientras se ejecuta. STOP/reanudación conservan estado;
   cambios científicos requieren contrato/run nuevo, manteniendo el anterior.

## Arranque futuro, cuando las dependencias estén resueltas

El siguiente ejemplo describe la ruta prevista de una **versión aún no creada**:
`docs/autonomy/research/ENABLED_PLAN_A.md`. No se proporciona ahora un archivo con
ese nombre para impedir lanzar inadvertidamente el estudio.

```sh
.venv/bin/python -m experiments.autonomy.run run \
  --plan docs/autonomy/research/ENABLED_PLAN_A.md \
  --output experiments/results/research_bigfive_v1/A

.venv/bin/python -m experiments.autonomy.run status \
  --output experiments/results/research_bigfive_v1/A

.venv/bin/python -m experiments.autonomy.run stop \
  --output experiments/results/research_bigfive_v1/A
```

No añadir `launch` dentro de una tarea: el supervisor existente debe esperar al
entrenador, verificar su recibo y revisarlo. Reanudar con `run` y el mismo output,
no crear otro directorio para eludir un error. No editar `state.json`.

## Aceptación previa al lanzamiento

- Cada contrato tiene bindings reales de sus tareas, dependencias cerradas o
  fallbacks explícitos, pruebas y presupuestos materializados. P09b queda
  deliberadamente sin implementar hasta completar P09a. Doce tareas totales.
- Candidatos/configuraciones/prompts/modelos fijados; seeds/splits preservados.
- Se demuestra selección interna del procedimiento completo y ausencia de fuga
  desde evaluación externa, test o profesor/auxiliares.
- Los scores externos solo se liberan después del sellado; el reviewer recibe
  exclusivamente la evidencia autorizada. Read-only no equivale a ocultación
  criptográfica de los datos: controlar el lector y revisar logs.
- Artefactos previos intactos y firmas compatibles; cálculo de hashes grandes
  secuencial/streaming, sin cargar veinte GiB en RAM con `read_bytes`.
- Recursos y coste LLM viables. Ninguna dependencia obligatoria se oculta como
  tarea «completada». Registrar dependencias opcionales bloqueadas y estudio parcial.

## Saldo entre contratos A y B

La [adaptación ROME](../../rome_bigfive.md) fija las dos etapas. A conserva
predicciones externas selladas; su cierre publica solo comparación interna,
calidad/coste y recibos. B comprueba fuentes de A, recibo P09a, presupuesto ya
consumido y ausencia de acceso a scores externos. El método principal de
generación no acepta etiquetas de train, validación ni test. Q4 condicionado se
retira de esta versión; los checkpoints oficiales no se transfieren al corpus.

El supervisor mantiene estados separados para A y B, pero el verificador inicial
de B impone saldo global: 160 CPU h, 60 GPU h, 200 wall h de trabajo, 60 GiB,
64 llamadas y 28 días desde creación de A. Fijar `max_seconds` de B al plazo
restante y `max_codex_calls` al saldo restante antes de iniciarlo. No reiniciar
los límites creando otro run. El estudio solo está completo cuando ambos
contratos y P10 terminan; `complete` de A significa únicamente A completo.
No se han creado planes habilitados ni directorios de ejecución A/B.

Para B se materializa `ENABLED_PLAN_B.md` y un output separado
`experiments/results/research_bigfive_v1/B`, enlazando recibos/saldo de A.
Ambos nombres de plan habilitado siguen sin existir en esta entrega.

La enmienda v3 [AUDIT_POLICY.md](AUDIT_POLICY.md) elimina dependencias humanas de la ejecución exploratoria. Los contratos históricos permanecen inmutables. Las nuevas tareas usan dos modelos ciegos y los mismos presupuestos acumulados.


## Ejecución v4 autorizada

Ver `AUTONOMOUS_COMPUTE_V4.md` y la enmienda v4 de RESEARCH_PLAN.md.
El contador de ajustes y tokens locales es informativo. Se conservan las
cotas reales, su consumo y su fecha inicial. El veto histórico de 25.000
permanece archivado, sin poder de bloqueo sobre v4. Hay informes descriptivos
por experimento nested completo, sin uso para selección. Pooling Ridge y
recuperación pueden ejecutarse contra el ensemble original antes del híbrido
posterior; ello no equivale a completar su fase de consolidación.
