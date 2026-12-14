# Ejecución autónoma con Codex CLI

Un supervisor Python externo ejecuta un **plan Markdown finito**, espera trabajos
sin mantener una inferencia abierta, verifica sus salidas y abre una sesión nueva
de `codex exec` para analizar cada intento. Se reutilizan los entrenadores y los
checkpoints existentes. No hay servidor, base de datos, cola, SDK de OpenAI ni
framework nuevo. El supervisor solo depende de la biblioteca estándar de Python.

La entrega activa exclusivamente [SMOKE_PLAN.md](SMOKE_PLAN.md). El
[plan completo de investigación](RESEARCH_PLAN.md) ya concreta corpus, MBTI,
Kernel/Late Fusion, híbrido, Statistical Pooling, selección de posts, evidencia
LLM, ROME y evaluación final. Sigue **deshabilitado**: se ha solicitado preparar
el estudio, no iniciarlo. Su [matriz de fases](research/PHASES.json) y
[guía de materialización](research/EXECUTION.md) identifican los métodos y
verificadores pendientes; el supervisor existente se conserva sin cambios.
La [revisión de ROME y BFI-2](../rome_bigfive.md) divide P09 en una comparación
simple Ridge/CatBoost y una implementación posterior del MoE, con dos contratos
secuenciales sin scores externos entre ellos y presupuesto global compartido.
La [validación realizada](VALIDATION.md) recoge los resultados y enlaza sus recibos.

**Actualización del 10/12/2026:** el usuario ha autorizado implementar y ejecutar.
Se han ejecutado contratos técnicos con este supervisor; la investigación
completa sigue pendiente de gates e integración. Ver
[estado de ejecución y recibos](research/EXECUTION_STATUS.md).

## Qué se estudió y qué se reutiliza

Se revisaron las implementaciones, además de los README, en estas revisiones:

| Proyecto | Revisión inspeccionada | Mecanismo y adaptación |
| --- | --- | --- |
| SantanderAI/ralph | `0b710b21802913fea395b7db7fa9b886518eee1b` | `ralph-loop.sh`: sesión nueva por iteración, prompt por stdin, logs y señal `stop.md`. Reutilizamos ese patrón con una tarea finita por intervención. |
| karpathy/autoresearch | `228791fb499afffb54b46200aca536f79142f117` | `program.md`, `prepare.py`, `train.py`: evaluador fijo, entrenamiento acotado, baseline y registro de keep/discard/crash. Conservamos evaluación fija y todos los intentos; no trasplantamos su entrenamiento de lenguaje. |
| leo-lilinxiao/codex-autoresearch | `0089369d803a2f3fa2a804aaf854c194cbc00241` | `scripts/autoresearch.py`, `autoresearch_core.py`, `references/background.md`: controlador separado, un `codex exec` por experimento, contrato, historial y validación de recibos. Adaptamos esos principios sin instalar la skill ni importar su control de Git. |

Referencias exactas al código:

- [ralph-loop.sh](https://github.com/SantanderAI/ralph/blob/0b710b21802913fea395b7db7fa9b886518eee1b/ralph-loop.sh)
  y [prompt.md](https://github.com/SantanderAI/ralph/blob/0b710b21802913fea395b7db7fa9b886518eee1b/prompt.md).
- [program.md](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md),
  [prepare.py](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/prepare.py)
  y [train.py](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/train.py).
- [controlador Codex](https://github.com/leo-lilinxiao/codex-autoresearch/blob/0089369d803a2f3fa2a804aaf854c194cbc00241/scripts/autoresearch.py),
  [primitivas](https://github.com/leo-lilinxiao/codex-autoresearch/blob/0089369d803a2f3fa2a804aaf854c194cbc00241/scripts/autoresearch_core.py)
  y [background](https://github.com/leo-lilinxiao/codex-autoresearch/blob/0089369d803a2f3fa2a804aaf854c194cbc00241/references/background.md).

**Por qué esta adaptación:** Ralph no comprueba por sí mismo la validez científica
ni el resultado de una tarea: un bucle de invocaciones no basta. Karpathy mantiene
al agente encargado de lanzar y revisar entrenamientos de cinco minutos; su
`LOOP FOREVER` no es adecuado para un plan acotado ni para selección repetida sobre
OOF externo. El proyecto de Leo ya ofrece un controlador útil, pero sus dos
archivos de control y primitivas suman más de 2.800 líneas, y su contrato presupone
una rama limpia, commits y reverts automáticos. Este checkout contiene trabajo
previo sin confirmar. Aquí se conservan todos los cambios del usuario: el
supervisor no ejecuta checkout, reset, commit ni revert.

No se ha copiado código de terceros ni se han instalado esas skills. La parte
importante reutilizada como implementación es la que **ya está en este repo**:

| Componente existente | Uso |
| --- | --- |
| `experiments/semantic_mil/engine.py` | Entrenamiento anidado, normalización por fit, selección interna, refits, checkpoints y cachés firmadas. |
| `bigfive/mil.py`, `bigfive/models.py` | Modelos, máscaras por rasgo, Ridge y métricas. |
| `tests/test_semantic_mil.py` | Datos sintéticos, protocolo reducido y pruebas reales de leakage y reanudación exacta. |
| `experiments/semantic_mil/analysis.py`, `report.py` | Validación de embeddings e informes para la futura investigación. |
| `experiments/joint_fusion/` | Reutilización rigurosa de calibraciones locales y análisis de fusiones. |
| `experiments/run.py` | Compatibilidad para scripts históricos cuando una futura tarea los necesite. |

## Uso inmediato

Desde la raíz, con el entorno ya instalado y el login de Codex existente:

```sh
codex login status
.venv/bin/python -m unittest discover -s tests -p test_autonomy.py -v

# Prueba completa: 5 fases, Codex real, caída automática y recuperación.
# El directorio debe ser nuevo.
.venv/bin/python -m experiments.autonomy.validate \
  --output experiments/results/autonomy/mi-validacion
```

La variante normal ejecuta o reanuda el mismo contrato:

```sh
.venv/bin/python -m experiments.autonomy.run run \
  --plan docs/autonomy/SMOKE_PLAN.md \
  --output experiments/results/autonomy/mi-ejecucion

# Separar del terminal:
.venv/bin/python -m experiments.autonomy.run launch \
  --output experiments/results/autonomy/mi-ejecucion

.venv/bin/python -m experiments.autonomy.run status \
  --output experiments/results/autonomy/mi-ejecucion
```

`launch` devuelve PID y log de arranque. Consulta `status`/`controller.log` para
comprobar que arrancó: el retorno de `launch` solo confirma la creación del proceso.
Un lock impide dos supervisores concurrentes sobre la misma ejecución.

Para sesiones de horas o días es preferible el gestor de servicios del equipo:

```sh
systemd-run --user --unit=bigfive-autonomy \
  --property="WorkingDirectory=$PWD" \
  --property=Restart=on-failure --property=RestartSec=30 \
  --property=StartLimitBurst=3 --property=StartLimitIntervalSec=3600 \
  "$PWD/.venv/bin/python" -u -m experiments.autonomy.run run \
  --plan "$PWD/docs/autonomy/SMOKE_PLAN.md" \
  --output "$PWD/experiments/results/autonomy/mi-servicio"
```

El comando anterior sigue siendo un smoke test. La investigación real necesita
su propio contrato habilitado y sus presupuestos explícitos. El servicio hereda
el HOME del mismo usuario; si usas un `CODEX_HOME` distinto, pásalo mediante
`--setenv=CODEX_HOME=/ruta/existente`. No se copian credenciales ni se usa una API
key. El usuario debe tener un bus systemd activo; en el entorno de esta validación
no estaba disponible y se verificó la independencia mediante procesos separados.
`launch` sobrevive al terminal, pero un contenedor o gestor que elimine su grupo
de procesos puede terminarlo. systemd ofrece un ciclo de vida más apropiado.
Tras un reinicio físico vuelve a ejecutar `run` con el mismo directorio; el
servicio transitorio no se reinstala solo. El equipo debe permanecer despierto.

## Flujo y persistencia

```text
supervisor Python
  -> trabajador externo: comando de la tarea + verificador
  -> recibo durable (éxito, fallo o timeout)
  -> trabajador breve: codex exec + respuesta JSON
  -> análisis guardado -> siguiente tarea o reintento acotado -> parada
```

El entrenamiento empieza y termina **antes** de invocar a Codex. Puede durar
horas: solo viven Python y el entrenador. Cada trabajador externo tiene sesión
de procesos propia, timeout propio, identidad PID + arranque + boot-id, logs y
recibo atómico. Si muere únicamente el supervisor, el nuevo supervisor se une al
mismo trabajo. Si muere el trabajador, la ausencia de recibo significa fallo,
nunca éxito; el reintento usa los checkpoints que soporte el entrenador.
Si sobrevive el comando de entrenamiento a su wrapper, el controlador espera
su terminación (y asume su timeout) antes de registrar el resultado desconocido
y reintentar. Si la caída ocurre antes de registrar la identidad del comando,
se bloquea para inspección, evitando un relanzamiento potencialmente duplicado.

Los checkpoints de MIL existentes conservan optimizador, RNG, época, paciencia,
mejor modelo e historial. El supervisor no inventa checkpoints para comandos que
no los tengan: esos comandos deben ser idempotentes o usar directorios separados.
Los comandos de tareas deben permanecer en primer plano y esperar a sus hijos;
no se deben pasar lanzadores que hagan doble fork y devuelvan éxito antes de
terminar el entrenamiento. Para MIL, la futura tarea de entrenamiento usará
`--worker` después de pasar sus gates, en vez de anidar dos supervisores.

En cada ejecución se guardan:

| Archivo | Función |
| --- | --- |
| `manifest.json` | Plan, hashes de código/protocolo, Python y binario Codex. Inmutable. |
| `state.json` | Estado autoritativo y atómico: tareas terminadas, intentos, etapa y trabajo activo. |
| `PROGRESS.md` | Checkboxes generados a partir del estado. |
| `events.jsonl` | Historial append-only con fsync de ejecuciones, análisis y paradas. |
| `attempts/TAREA-NN/job.json` | Comandos exactos, entorno y timeout. |
| `attempts/TAREA-NN/worker.json`, `result.json` | Identidad del trabajador, tiempos y códigos de salida de comando/verificador. |
| `attempts/TAREA-NN/command.json` | Identidad del comando hijo para impedir reintentos concurrentes si desaparece el wrapper. |
| `attempts/TAREA-NN/step-*.log` | stdout/stderr completos, también de los intentos fallidos. |
| `attempts/TAREA-NN/review-NN/` | Prompt en `job.json`, esquema, eventos de Codex, respuesta y recibo. |
| `attempts/TAREA-NN/analysis.json` | Análisis de Codex de ese intento. |
| `REPORT.md`, `validation.json` | Informe sintético y pruebas adicionales de la validación real. |

Los resultados quedan bajo `experiments/results/`, ya excluido de Git. Los
recibos y logs no se rotan ni se borran. `state.json` es la autoridad para
reanudar; `events.jsonl` sirve de auditoría. Se reserva cada intento y llamada
antes de arrancarlo: una caída no reinicia los contadores. Si falta o se corrompe
el estado, el sistema se detiene; no reconstruye éxitos por intuición. No edites
manualmente el estado para desbloquear ejecuciones.

## Paradas y límites

```sh
.venv/bin/python -m experiments.autonomy.run stop \
  --output experiments/results/autonomy/mi-ejecucion

# Reanudación de una parada voluntaria:
rm experiments/results/autonomy/mi-ejecucion/STOP
.venv/bin/python -m experiments.autonomy.run run \
  --output experiments/results/autonomy/mi-ejecucion
```

`stop` y SIGTERM/SIGINT detienen el supervisor y dejan que el trabajo actual
termine con su propio timeout; la reanudación recoge ese recibo sin duplicarlo.
No son una orden para abortar el entrenamiento. `complete`, `failed`, `blocked`
y `budget_exhausted` son estados terminales. Repetir `run` sobre una ejecución
terminada no consume llamadas ni repite tareas. Un fallo de protocolo o un
presupuesto agotado requiere corregir la causa y crear una ejecución nueva,
conservando la anterior. Los checkpoints nativos pueden reutilizarse cuando
sus firmas sigan coincidiendo.

El plan limita intentos por tarea, revisiones Codex por intento, llamadas totales
y tiempo total desde la creación, incluido el tiempo apagado. El timeout de
tarea se aplica **a cada comando** (trabajo y verificación); el de Codex es
independiente. Una tarea agotada no da paso a las siguientes. Una salida 0 sin
evidencia válida o sin respuesta JSON válida de Codex no cuenta como progreso.
Al agotar tiempo total no se programan trabajos nuevos; un trabajo ya activo
conserva su timeout y recibo. No hay un bucle de búsqueda de mejoras indefinido.

## Protección científica

1. Plan, candidatos, semillas, folds, código de evaluación y dependencias
   declaradas quedan firmados antes de ejecutar. Se comprueban antes y después
   de cada trabajo y al reanudar; cualquier cambio detiene el contrato.
2. Los comandos/verificadores son argv fijos. Codex devuelve exclusivamente
   `decision` y `analysis`: nunca se convierte su salida en shell ni en parámetros
   del siguiente experimento. Puede vetar la continuación, pero no adaptar la
   búsqueda a un resultado externo. La mejora de RMSE no es criterio de avance:
   una tarea termina al producir evidencia válida, también si el modelo empeora.
3. Las decisiones de normalización, early stopping, hiperparámetros y fusión
   siguen el evaluador anidado existente. Las pruebas alteran etiquetas externas
   y exigen decisiones/predicciones idénticas. Los autores son la unidad de split.
4. Durante entrenamiento, Codex recibe resúmenes de selección interna y
   verificaciones, sin etiquetas, datos brutos ni scores externos. El informe
   externo llega al final, cuando no queda entrenamiento por seleccionar.
5. Test permanece sin etiquetas; se mantiene el filtrado de resultados explícitos
   Big Five. Repetir variantes por lo observado en OOF externo convertiría esa
   evaluación en exploratoria, aunque el código de cada fit fuera correcto.

`--sandbox read-only`, `approval_policy=never` y `--ignore-user-config` reducen
escrituras y evitan cargar servidores configurados por el usuario; la última
opción **conserva la autenticación actual**. Se pide no usar herramientas y se
proporciona la evidencia directamente. Read-only no oculta todos los archivos
legibles del sistema y un hash detecta cambios, no es una barrera contra un
operador malicioso. La garantía científica efectiva aquí es el contrato finito
inmutable y el evaluador probado, no una supuesta hermeticidad del agente.
Un plan con código nuevo exige añadir sus verificadores y fuentes a `protected`.

La interfaz CLI se comprobó con `codex-cli 0.174.0`, `codex exec --help` y una
invocación real. Véase también la
[documentación de ejecución no interactiva](https://developers.openai.com/codex/noninteractive/).
En el sandbox de la sesión, Codex no podía crear su estado local fuera del repo;
las pruebas reales se ejecutaron con la autorización del entorno para esa
escritura. No se usó `--dangerously-bypass-approvals-and-sandbox`.
