# Embeddings por publicación

Corpus: `data/processed_v3/posts_clean.csv`, completo, train + test, sin muestreo.
Cada fila mantiene el orden del CSV; no se agregan publicaciones ni autores.

```sh
uv run python -m bigfive.post_embeddings
```

El mismo comando reanuda lo pendiente. Requiere acceso a CUDA y las revisiones
fijadas en `data/models/post_embeddings/`. `--models mpnet` permite ejecutar una
sola extracción. SIGINT/SIGTERM guarda el chunk actual antes de detenerse.

Salida: `data/features_v3/post_embeddings/`.

- `inputs/post_index.npy`: fila → `source_post_id`, `author_index`, `author_post_index`.
- `inputs/authors.csv`: autor → username, split, fila original y número de posts.
- `inputs/body_offsets.npy` y `bodies.utf8`: cuerpos exactos para lectura/reanudación.
- Cada modelo: `embeddings.npy` FP16, `done.npy`, `raw_token_lengths.npy` y `manifest.json`.

```python
import numpy as np
X = np.load('data/features_v3/post_embeddings/luar/embeddings.npy', mmap_mode='r')
```

| Modelo | Dimensión | Máximo de tokens | Inferencia |
|---|---:|---:|---|
| [Big5 MPNet](https://huggingface.co/NextGen-Institute/big5-personality-mpnet) | 768 | 384 | Media con máscara + normalización L2 |
| [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | 768 | 384 | Media con máscara + normalización L2 |
| [LUAR](https://huggingface.co/rrivera1849/LUAR-MUD-MV-Qwen) | 512 | 40960 | `forward(output_type='multi')`, episodio individual `[B,1,L]`, padding derecho |
| [Qwen3](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 1024 | 32768 | Último token + normalización L2, padding izquierdo |

LUAR conserva su atención, residual, LayerNorm y proyección aprendida. Cada post
es un episodio individual por decisión del usuario: no recibe contexto de otros
posts. Sus 32 tokens de entrenamiento no se usan como límite de inferencia.
Su clase oficial se instancia sin cambios y se carga el checkpoint completo con
`strict=True`: su cargador genérico es incompatible con Transformers 5 porque
omite la inicialización de metadatos de pesos compartidos.
Qwen recibe texto sin instrucciones ni plantilla de chat. El truncamiento a los
límites anteriores se contabiliza, sin modificar los cuerpos originales.

Las revisiones, hashes de datos/modelos/código, precisión y versiones se fijan en
los manifiestos. Los batches se ordenan localmente por longitud, con presupuesto
de tokens, prefetch de tokenización y reducción automática ante OOM. Las filas
se escriben en su posición original; datos y metadatos se sincronizan antes de
marcar `done`. No se entrenan predictores ni se calculan métricas de personalidad.

`extraction.log` muestra el avance y `manifest.json` de cada modelo indica si ha
terminado. La verificación final comprueba todas las filas, los hashes y que el
corpus/splits no han cambiado:

```sh
uv run python -m experiments.scripts.verify_post_embeddings
```

El monitor iniciado con `--wait` guarda automáticamente `verification.json`
cuando los cuatro modelos terminan.

## Reanudación gestionada

LUAR y Qwen3 continúan mediante el servicio de usuario
`teclin-post-embeddings-resume.service`. Los dos MPNet completos quedan excluidos.
El wrapper `experiments/scripts/resume_post_embeddings.py` conserva el código
original del extractor, sus firmas y todos los checkpoints. Publica el PID real
y ejecuta el extractor con `exec`; systemd lo recupera ante fallos.

```sh
systemctl --user status teclin-post-embeddings-resume
tail -f data/features_v3/post_embeddings/extraction.log
uv run python -m experiments.semantic_mil.run --status
```

El supervisor MIL detecta el PID actualizado. Al terminar ambos encoders,
verificará los cuatro caches y continuará con los experimentos, incluida HTSA.
