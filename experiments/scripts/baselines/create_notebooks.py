#!/usr/bin/env python3
"""Create the two baseline notebooks with shared notation and report layout."""

from pathlib import Path
from textwrap import dedent

import nbformat


ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return nbformat.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nbformat.v4.new_code_cell(dedent(text).strip())


PROTOCOL = r'''
## 1. Protocolo y notación comunes

Una fila representa un **autor**. Se usan cinco folds externos de autores,
con `SEMILLA = 20261125`, compartidos por todos los baselines.

| Símbolo / variable | Significado |
|---|---|
| `RASGOS` | Las cinco columnas, en el orden de la entrega |
| `y_train[u, r]` | Etiqueta del autor $u$ y rasgo $r$; NaN si falta |
| `mask_train[u, r]` | Indica que la etiqueta está observada |
| `folds_train[u]` | Fold externo del autor, entre 0 y 4 |
| `pred_oof[u, r]` | Predicción obtenida sin entrenar con el autor $u$ |
| `pred_test[u, r]` | Predicción final para un autor de test |

La métrica principal concatena las predicciones fuera de muestra (OOF) de
todos los folds y calcula **una vez**:

$$\mathrm{RMSE}_r=\sqrt{\frac{\sum_u m_{u,r}(y_{u,r}-\hat y^{OOF}_{u,r})^2}
{\sum_u m_{u,r}}},\qquad
\mathrm{RMSE}_{medio}=\frac{1}{5}\sum_{r=1}^5\mathrm{RMSE}_r.$$

No se sustituye por la media de los cinco scores de folds ni por una única
raíz del MSE global. Este último se muestra solo como diagnóstico secundario.
Las etiquetas ausentes se ignoran por rasgo; **0 es válido**.
Los autores sin texto permanecen en la evaluación y reciben la media del
entrenamiento correspondiente. Las predicciones se recortan a [0, 100],
sin redondearlas. Las tablas muestran tres decimales en ambos notebooks.
'''

IMPORTS = '''
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / 'pyproject.toml').exists() and (p / 'data/authors_train.csv').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
assert Path(sys.prefix).resolve() == (ROOT / '.venv').resolve(), 'Selecciona el kernel de .venv'

from baselines.common import (RASGOS, SEMILLA, N_FOLDS, load_dataset, trait_means,
                              result_tables, show_results, save_results)
'''

DATA = '''
datos = load_dataset(ROOT)
y_train = datos['y_train']
mask_train = datos['mask_train']
folds_train = datos['folds_train']

tabla_datos = pd.DataFrame([
    {'conjunto': 'train', 'n_autores': len(datos['train']),
     'con_texto': int((datos['posts_train'] > 0).sum()),
     'sin_texto': int((datos['posts_train'] == 0).sum()),
     'etiquetas_observadas': int(mask_train.sum())},
    {'conjunto': 'test', 'n_autores': len(datos['test']),
     'con_texto': int((datos['posts_test'] > 0).sum()),
     'sin_texto': int((datos['posts_test'] == 0).sum()),
     'etiquetas_observadas': 0},
])
display(tabla_datos)
tabla_particiones = pd.DataFrame([
    {'fold': fold, 'n_train': int((folds_train != fold).sum()),
     'n_validacion': int((folds_train == fold).sum())} for fold in range(N_FOLDS)
])
display(tabla_particiones)
'''

REPORT = '''
tiempo_s = time.perf_counter() - inicio
tablas = result_tables(MODELO, datos, pred_oof, tiempo_s)
show_results(tablas)
'''

REPORT_TEXT = '''
## 5. Resultados con el formato común

En ambos notebooks aparecen las mismas cuatro tablas:

1. **Resumen:** RMSE OOF medio (principal), RMSE global (secundario), cobertura y tiempo.
2. **Por rasgo:** RMSE y número de etiquetas observadas; `MEDIA` promedia los cinco RMSE.
3. **Por fold:** diagnóstico de estabilidad; su media no sustituye al score OOF principal.
4. **Por disponibilidad de texto:** todos, con texto y sin texto. El resultado principal
   siempre incluye a toda la población.

Los valores del informe son referencias de otro experimento, no resultados
de estos notebooks. Aquí solo se muestran métricas calculadas en esta ejecución.
'''

EXPORT_TEXT = '''
## 6. Exportación y reproducibilidad

Se guardan las cuatro tablas, las predicciones OOF y test (CSV y NumPy), el
modelo final y los parámetros, versiones y hashes de entrada. Las filas
respetan el orden original de autores. Las predicciones de test contienen
`username` y los cinco rasgos, sin inventar un nombre de equipo.

Al ejecutar de nuevo, se actualizan únicamente los resultados generados de
este baseline. Los CSV originales y el preprocesado se conservan.
'''


def mean_cells():
    return [
        md('# 01 · Baseline: media por rasgo\n\nTECLIN - BIG FIVE (P5). '
           'Referencia sin información textual: aprender una constante por rasgo.'),
        md(PROTOCOL), code(IMPORTS),
        md('## 2. Datos y configuración'),
        code("MODELO = 'media'\nSALIDA = ROOT / 'data/baselines/media'"), code(DATA),
        md(r'''## 3. Validación externa por autor

            Para cada fold y rasgo se calcula la media **solo con las etiquetas
            observadas de los otros cuatro folds**:

            $$\hat y_{u,r}=\mu_r^{train(fold(u))}.$$

            Se predice a todos los autores del fold reservado. La media global
            de todas las etiquetas no se utiliza para calcular el score OOF.'''),
        code('''
            inicio = time.perf_counter()
            pred_oof = np.full(y_train.shape, np.nan)
            asignaciones = np.zeros(len(y_train), dtype=int)
            medias_por_fold = []
            for fold in range(N_FOLDS):
                indices_train = np.flatnonzero(folds_train != fold)
                indices_validacion = np.flatnonzero(folds_train == fold)
                media_fold = trait_means(y_train[indices_train])
                pred_oof[indices_validacion] = media_fold
                asignaciones[indices_validacion] += 1
                medias_por_fold.append({'fold': fold, **dict(zip(RASGOS, media_fold))})
            assert np.all(asignaciones == 1)
            assert np.isfinite(pred_oof).all()
            pred_oof = np.clip(pred_oof, 0, 100)
            tabla_medias = pd.DataFrame(medias_por_fold)
            display(tabla_medias.style.format({r: '{:.3f}' for r in RASGOS}).hide(axis='index'))
        '''),
        md('''## 4. Ajuste final y predicción de test

            Terminada la evaluación OOF, se calcula una media por rasgo usando
            todo train observado. Los 323 autores de test reciben esas cinco
            constantes, incluidos los que no tienen publicaciones.'''),
        code('''
            media_train = trait_means(y_train)
            pred_test = np.broadcast_to(media_train, (len(datos['test']), len(RASGOS))).copy()
            pred_test = np.clip(pred_test, 0, 100)
            modelo_final = {'kind': MODELO, 'prior': media_train, 'traits': RASGOS}
            display(pd.DataFrame({'rasgo': RASGOS, 'media_train': media_train})
                    .style.format({'media_train': '{:.3f}'}).hide(axis='index'))
        '''),
        md(REPORT_TEXT), code(REPORT), md(EXPORT_TEXT),
        code('''
            save_results(SALIDA, MODELO, datos, pred_oof, pred_test, tablas,
                         config={'uses_text': False, 'hyperparameters': None},
                         model=modelo_final, extra_tables={'medias_por_fold': tabla_medias})
            display(pd.DataFrame(pred_test, columns=RASGOS)
                    .assign(username=[a['username'] for a in datos['test']])
                    [['username', *RASGOS]].head().round(3))
        '''),
    ]


def ridge_cells():
    return [
        md('# 02 · Baseline: TF-IDF de palabras + Ridge\n\nTECLIN - BIG FIVE (P5). '
           'Baseline léxico supervisado, con selección de regularización por rasgo.'),
        md(PROTOCOL), code(IMPORTS),
        code('''
            import json
            import joblib
            from scipy import sparse
            from threadpoolctl import threadpool_limits
            from baselines.common import compare_results, rmse_by_trait
            from baselines.lexical import (load_word_counts, fold_tfidf, gram_matrices,
                                           ridge_grid, choose_alphas, fit_final_ridge)
        '''),
        md('## 2. Datos y configuración'),
        code('''
            MODELO = 'tfidf_words_ridge'
            SALIDA = ROOT / 'data/baselines/tfidf_words_ridge'
            CACHE_CONTEOS = ROOT / 'data/features/raw_word_counts'
            FEATURES_FINALES = ROOT / 'data/features/tfidf_full'
            MAX_FEATURES = 200_000
            MIN_DF = 3
            N_FOLDS_INTERNOS = 3
            ALPHAS = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
            N_HILOS = 4
            print('Alphas candidatos:', ALPHAS)
        '''), code(DATA),
        md('''### Conteos reutilizables y TF-IDF aprendido dentro de cada partición

            Se utiliza todo `posts_clean.csv`, sin truncar ni limitar posts. Cada
            autor es un documento. Palabras y bigramas conservan contracciones
            y pronombres de una letra; no se eliminan stopwords.

            Para acelerar la validación anidada se cachean **conteos sin filtrar**
            de los autores de train. Sus columnas son un índice alfabético de
            términos candidatos. Dentro de cada partición se calculan de nuevo
            la frecuencia por autor, el corte `min_df=3`, las 200.000 características
            más frecuentes y el IDF. Los términos exclusivos de validación tienen
            frecuencia cero en entrenamiento y quedan fuera.

            Este procedimiento se ha contrastado con `TfidfVectorizer` ajustado
            directamente sobre cada partición. Se usa TF sublineal, IDF suavizado
            y normalización L2. Las matrices finales ya existentes se reservan
            para el ajuste final, no se dividen para validar.'''),
        code('''
            inicio = time.perf_counter()
            conteos_train = load_word_counts(datos, CACHE_CONTEOS)
            print('Matriz de conteos sin filtrar:', conteos_train.shape)
            manifest_features = json.loads((FEATURES_FINALES / 'manifest.json').read_text())
            metadata_conteos = json.loads((CACHE_CONTEOS / 'metadata.json').read_text())
            assert manifest_features['sources'] == metadata_conteos['signature']['sources']
            X_words_train = sparse.load_npz(FEATURES_FINALES / 'words/X_train.npz')
            X_words_test = sparse.load_npz(FEATURES_FINALES / 'words/X_test.npz')
            vectorizer_words = joblib.load(FEATURES_FINALES / 'words/vectorizer.joblib')
            X_comprobacion, _, _, _ = fold_tfidf(
                conteos_train, np.arange(len(y_train)), np.array([0]), MIN_DF, MAX_FEATURES)
            diferencia = X_comprobacion - X_words_train
            error_maximo = float(np.abs(diferencia.data).max(initial=0))
            assert error_maximo < 1e-6, 'Las características finales no coinciden'
            del X_comprobacion, diferencia
            print('Compatibilidad con TF-IDF final verificada; error máximo:', error_maximo)
        '''),
        md(r'''## 3. Validación externa por autor y selección interna de alpha

            Se entrena una regresión independiente por rasgo, con intercepto:

            $$\min_{w_r,b_r}\sum_{u\in train:m_{u,r}=1}
            (y_{u,r}-x_u^\top w_r-b_r)^2+\alpha_r\|w_r\|_2^2.$$

            Dentro de cada fold externo, tres folds internos eligen `alpha`
            por rasgo según su RMSE OOF interno. Después se reajusta TF-IDF
            sobre todo el entrenamiento externo y se predice su validación.
            El fold externo no participa en vocabulario, IDF ni elección de alpha.

            La solución dual de Ridge permite trabajar con matrices de Gram de
            tamaño autores × autores. Es numéricamente equivalente a Ridge con
            intercepto y ha sido contrastada con scikit-learn. Las etiquetas
            ausentes se excluyen por rasgo; los vectores cero reciben su prior.'''),
        code('''
            pred_oof = np.full(y_train.shape, np.nan)
            asignaciones = np.zeros(len(y_train), dtype=int)
            alphas_por_fold = []
            busqueda_interna = []
            with threadpool_limits(limits=N_HILOS):
                for fold in range(N_FOLDS):
                    indices_train = np.flatnonzero(folds_train != fold)
                    indices_validacion = np.flatnonzero(folds_train == fold)
                    alpha_fold, scores_internos = choose_alphas(
                        conteos_train, y_train, indices_train, ALPHAS, MIN_DF, MAX_FEATURES,
                        N_FOLDS_INTERNOS, SEMILLA + fold + 1, label=f'Externo {fold}')
                    alphas_por_fold.append({'fold': fold, **dict(zip(RASGOS, alpha_fold))})
                    for j, rasgo in enumerate(RASGOS):
                        for a, alpha in enumerate(ALPHAS):
                            busqueda_interna.append({'fold': fold, 'rasgo': rasgo,
                                                     'alpha': float(alpha),
                                                     'RMSE_interno': float(scores_internos[j, a])})
                    X_fit, X_validacion, _, _ = fold_tfidf(
                        conteos_train, indices_train, indices_validacion, MIN_DF, MAX_FEATURES)
                    K_fit, K_validacion = gram_matrices(X_fit, X_validacion)
                    pred_grid, _ = ridge_grid(K_fit, K_validacion, y_train[indices_train],
                                              X_validacion.getnnz(axis=1) == 0, ALPHAS)
                    for j in range(len(RASGOS)):
                        a = int(np.flatnonzero(ALPHAS == alpha_fold[j])[0])
                        pred_oof[indices_validacion, j] = pred_grid[:, j, a]
                    asignaciones[indices_validacion] += 1
                    score_fold = rmse_by_trait(y_train[indices_validacion],
                                               pred_oof[indices_validacion]).mean()
                    print(f'Externo {fold} terminado: RMSE medio {score_fold:.3f}; '
                          f'alphas {alpha_fold}', flush=True)
                    del X_fit, X_validacion, K_fit, K_validacion, pred_grid
            assert np.all(asignaciones == 1)
            assert np.isfinite(pred_oof).all()
            tabla_alphas = pd.DataFrame(alphas_por_fold)
            tabla_busqueda = pd.DataFrame(busqueda_interna)
            display(tabla_alphas.style.format({r: '{:.3g}' for r in RASGOS}).hide(axis='index'))
        '''),
        md('''## 4. Ajuste final y predicción de test

            Después de cerrar las predicciones OOF, se eligen los alphas finales
            mediante tres folds internos sobre todo train (`SEMILLA + 10000`).
            Se ajustan los cinco regresores con las etiquetas observadas y las
            características TF-IDF finales. Test nunca elige parámetros.
            Se conserva el prior para los autores sin características.'''),
        code('''
            with threadpool_limits(limits=N_HILOS):
                alpha_final, scores_finales = choose_alphas(
                    conteos_train, y_train, np.arange(len(y_train)), ALPHAS, MIN_DF,
                    MAX_FEATURES, N_FOLDS_INTERNOS, SEMILLA + 10000, label='Ajuste final')
                modelo_final, pred_test = fit_final_ridge(
                    X_words_train, X_words_test, y_train, alpha_final)
            modelo_final['kind'] = MODELO
            modelo_final['vectorizer'] = vectorizer_words
            tabla_alpha_final = pd.DataFrame({'rasgo': RASGOS, 'alpha': alpha_final})
            tabla_busqueda_final = pd.DataFrame([
                {'rasgo': rasgo, 'alpha': float(alpha),
                 'RMSE_interno': float(scores_finales[j, a])}
                for j, rasgo in enumerate(RASGOS) for a, alpha in enumerate(ALPHAS)
            ])
            display(tabla_alpha_final.style.format({'alpha': '{:.3g}'}).hide(axis='index'))
        '''),
        md(REPORT_TEXT), code(REPORT), md(EXPORT_TEXT),
        code('''
            save_results(SALIDA, MODELO, datos, pred_oof, pred_test, tablas,
                         config={'tfidf': manifest_features['views']['words']['parameters'],
                                 'alpha_grid': ALPHAS.tolist(), 'inner_folds': N_FOLDS_INTERNOS,
                                 'inner_seed_rule': 'SEMILLA + fold + 1',
                                 'final_inner_seed': SEMILLA + 10000,
                                 'final_alphas': alpha_final.tolist(),
                                 'solver': 'exact centered dual Ridge', 'threads': N_HILOS},
                         model=modelo_final,
                         extra_tables={'alphas_por_fold': tabla_alphas,
                                       'busqueda_interna': tabla_busqueda,
                                       'alphas_finales': tabla_alpha_final,
                                       'busqueda_final': tabla_busqueda_final})
            display(pd.DataFrame(pred_test, columns=RASGOS)
                    .assign(username=[a['username'] for a in datos['test']])
                    [['username', *RASGOS]].head().round(3))
        '''),
        md('''### Comparación con la media, bajo el mismo protocolo

            La diferencia es `RMSE de Ridge − RMSE de la media`: un valor
            negativo favorece a Ridge. Solo se comparan ejecuciones con los
            mismos autores, etiquetas y folds. No representa una evaluación
            independiente de cada decisión futura tomada con estos resultados.'''),
        code('''
            if (ROOT / 'data/baselines/media/metadata.json').exists():
                tabla_comparacion = compare_results(ROOT)
                tabla_comparacion.to_csv(ROOT / 'data/baselines/comparacion_baselines.csv', index=False)
                display(tabla_comparacion.style.format({
                    c: '{:.3f}' for c in tabla_comparacion if c != 'rasgo'
                }).hide(axis='index'))
            else:
                print('Ejecuta 01_baseline_media.ipynb para añadir la comparación.')
        '''),
    ]


def main():
    destination = ROOT / 'notebooks'
    destination.mkdir(exist_ok=True)
    for filename, cells in (('01_baseline_media.ipynb', mean_cells()),
                             ('02_baseline_tfidf_ridge.ipynb', ridge_cells())):
        path = destination / filename
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite an existing notebook: {path}')
        notebook = nbformat.v4.new_notebook(cells=cells, metadata={
            'kernelspec': {'display_name': 'TECLIN - BIG FIVE (P5)',
                           'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
        })
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        print(path)


if __name__ == '__main__':
    main()
