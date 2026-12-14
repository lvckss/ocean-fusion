# Ocean Fusion

Proyecto de TECLIN · BIG FIVE (P5).

```text
bigfive/       Corpus, características, modelos y pipeline reutilizable.
experiments/   Notebooks, scripts y resultados de las pruebas.
data/          Datos originales, corpus procesados y cachés de características.
docs/          Informe, enunciado y material de referencia.
tests/         Pruebas de la arquitectura y de la reorganización.
```

Los experimentos importan `bigfive`; `bigfive` es independiente de los experimentos.
La selección de parámetros y la validación anidada permanecen en los experimentos.

```sh
uv sync --locked
uv run python -m unittest discover -s tests -v
uv run python -m experiments.scripts.predict_current --check
```

El pipeline recibe publicaciones **ya preprocesadas**, agrupadas por autor.
La referencia actual usa `data/processed_v3/`: TF-IDF + Ridge, características
originales + CatBoost y fusión por rasgo calibrada con OOF interno.

[Experimentos y comandos](experiments/README.md) · [Informe](docs/Informe_BigFive.pdf)

[Análisis del código de Alejandro](docs/analisis_alejandro.md): rutas de la fuente,
métricas verificadas, diferencias de corpus y validación, y contexto para continuar.

[Ejecución autónoma con Codex CLI](docs/autonomy/README.md): estudio de Ralph y
Autoresearch, plan finito, reanudación y validación ligera con datos sintéticos.

[Plan de investigación Big Five](docs/autonomy/RESEARCH_PLAN.md): diez prioridades,
validación anidada, criterios, dependencias, presupuestos y controles del supervisor.
El contrato científico completo permanece deshabilitado. La preparación técnica
ya se ejecutó: [estado, bloqueos y recibos](docs/autonomy/research/EXECUTION_STATUS.md).

[Adaptación de ROME a regresión Big Five](docs/rome_bigfive.md): revisión del
código oficial, comparación inicial Ridge/CatBoost y alternativa BFI-2 de 60 ítems.


Los corpus, etiquetas, modelos, matrices, resultados y cachés se mantienen
localmente y están excluidos de Git. Consulta [Datos y artefactos](data/README.md)
para las rutas necesarias. Las pruebas de integración y la comprobación de
predicciones requieren esos archivos locales.
