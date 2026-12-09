# Experimentos

- `notebooks/v1/`: primeras pruebas.
- `notebooks/v2/`: RoBERTa, MIL, controles y características manuales.
- `notebooks/v3/`: corpus corregido, ablaciones CatBoost, SHAP y fusión.
- `notebooks/alejandro/`: trabajo original del compañero.
- `scripts/`: código histórico y herramientas de análisis.
- `results/v1/`, `v2/`, `v3/`: predicciones, métricas, figuras y modelos.

Las pruebas nuevas importan `bigfive`. Los scripts históricos conservan su código
y sus firmas; se ejecutan mediante el lanzador de compatibilidad:

```sh
uv run python -m experiments.run -m baselines.estilo_v3_suite --help
uv run python -m experiments.run -m baselines.execute_notebooks experiments/notebooks/v3/08_resumen_estudio.ipynb
uv run python -m experiments.run -m unittest discover -s experiments/scripts/baselines/tests -v
uv run python -m experiments.run -m unittest discover -s experiments/scripts/features/tests -v
uv run python -m experiments.run -m unittest discover -s experiments/scripts/preprocessing/tests -v
```

El lanzador transmite la compatibilidad a los kernels y procesos hijos. Para
ejecutar notebooks históricos, usa ese comando; abrirlos para leer no requiere
el lanzador. `data/baselines*` son enlaces a `results/`, para conservar las rutas
que aparecen en los notebooks. No hay copias duplicadas de los resultados.

Visor del corpus: `uv run python experiments/scripts/visor/server.py`.
Los README históricos conservan los comandos anteriores a la reorganización.
`relocation.json` registra las rutas y hashes anteriores al traslado.
