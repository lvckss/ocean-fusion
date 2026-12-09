#!/usr/bin/env python3
"""Create character and combined Ridge notebooks using the shared report template."""

from pathlib import Path

import nbformat

from baselines.create_notebooks import ridge_cells, md, code


ROOT = Path(__file__).resolve().parents[1]


def lexical_cells(combined=False):
    cells = ridge_cells()
    title = ('04 · TF-IDF de palabras + caracteres + Ridge' if combined else
             '03 · TF-IDF de caracteres + Ridge')
    model = 'tfidf_words_chars_ridge' if combined else 'tfidf_chars_ridge'
    views = ['words', 'chars'] if combined else ['chars']
    weights = {'words': 0.5, 'chars': 0.5} if combined else {'chars': 1.0}
    names = ['media', 'tfidf_words_ridge', 'tfidf_chars_ridge']
    if combined:
        names.append('tfidf_words_chars_ridge')
    cells[0] = md(f'# {title}\n\nTECLIN - BIG FIVE (P5). '
                  'Validación anidada por autor, con el mismo protocolo y tablas de los baselines anteriores.')
    cells[3] = code('''
        import json
        import joblib
        from scipy import sparse
        from threadpoolctl import threadpool_limits
        from baselines.common import compare_models, rmse_by_trait
        from baselines.lexical import (load_word_counts, load_char_counts, fold_tfidf,
                                       multi_view_grams, choose_alphas_views, ridge_grid,
                                       combine_feature_blocks, final_view_grams, fit_final_ridge)
        from features.tfidf import fingerprint
    ''')
    cells[5] = code(f'''
        MODELO = {model!r}
        VISTAS = {views!r}
        PESOS_VISTAS = {weights!r}
        SALIDA = ROOT / 'data/baselines' / MODELO
        FEATURES_FINALES = ROOT / 'data/features/tfidf_full'
        CACHE_GRAM = ROOT / 'data/features/tfidf_gram_cache'
        MAX_FEATURES = 200_000  # Por bloque, también en el combinado.
        MIN_DF = 3
        N_FOLDS_INTERNOS = 3
        ALPHAS = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
        N_HILOS = 4
        print('Vistas:', VISTAS, 'Pesos fijos:', PESOS_VISTAS)
        print('Alphas candidatos:', ALPHAS)
    ''')
    cells[7] = md('''
        ### Representaciones y reutilización de conteos

        Se usa todo `posts_clean.csv`, sin limitar a 2.000 publicaciones ni truncar
        documentos. Cada autor es un documento. La vista de caracteres utiliza
        `char_wb`, n-gramas 3–5 y conserva mayúsculas y puntuación. La vista de
        palabras, cuando está presente, mantiene la configuración anterior:
        palabras/bigramas, minúsculas, contracciones y pronombres de una letra.

        Los conteos sin filtrar son una caché de tokenización. En **cada partición**
        se vuelven a elegir términos con `min_df=3`, las 200.000 características
        más frecuentes por vista y el IDF. Los términos exclusivos de validación
        tienen frecuencia de entrenamiento cero y no se seleccionan. La equivalencia
        con `TfidfVectorizer` directo está cubierta por pruebas numéricas.

        Se usa TF sublineal, IDF suavizado y L2 por bloque. También se cachean las
        matrices de Gram por vista; sus claves incluyen autores de entrenamiento
        y validación, fuentes, parámetros y versiones. Son matrices sin etiquetas.
        Los kernels de caracteres se reutilizan entre estos dos experimentos;
        no se reutiliza un ajuste TF-IDF entre particiones diferentes.
    ''')
    cells[8] = code('''
        inicio = time.perf_counter()
        conteos_por_vista = {}
        contextos_por_vista = {}
        X_train_por_vista, X_test_por_vista, vectorizadores = {}, {}, {}
        manifest_features = json.loads((FEATURES_FINALES / 'manifest.json').read_text())
        contexto_final = fingerprint(FEATURES_FINALES / 'manifest.json')
        for vista in VISTAS:
            nombre_cache = 'raw_word_counts' if vista == 'words' else 'raw_char_counts'
            cache = ROOT / 'data/features' / nombre_cache
            cargar = load_word_counts if vista == 'words' else load_char_counts
            conteos_por_vista[vista] = cargar(datos, cache)
            metadata_conteos = json.loads((cache / 'metadata.json').read_text())
            contextos_por_vista[vista] = metadata_conteos['signature']
            assert manifest_features['sources'] == metadata_conteos['signature']['sources']
            X_train_por_vista[vista] = sparse.load_npz(FEATURES_FINALES / vista / 'X_train.npz')
            X_test_por_vista[vista] = sparse.load_npz(FEATURES_FINALES / vista / 'X_test.npz')
            vectorizadores[vista] = joblib.load(FEATURES_FINALES / vista / 'vectorizer.joblib')
            X_comprobacion, _, _, _ = fold_tfidf(
                conteos_por_vista[vista], np.arange(len(y_train)), np.array([0]),
                MIN_DF, MAX_FEATURES)
            diferencia = X_comprobacion - X_train_por_vista[vista]
            error_maximo = float(np.abs(diferencia.data).max(initial=0))
            assert error_maximo < 1e-6, 'Las características finales no coinciden'
            del X_comprobacion, diferencia
            print(f'{vista}: compatibilidad con TF-IDF final verificada; error máximo {error_maximo}')
    ''')
    cells[9] = md(r'''
        ## 3. Validación externa por autor y selección interna de alpha

        La regresión por rasgo utiliza el mismo objetivo que en el notebook 02:

        $$\min_{w_r,b_r}\sum_{u\in train:m_{u,r}=1}
        (y_{u,r}-x_u^\top w_r-b_r)^2+\alpha_r\|w_r\|_2^2.$$

        Dentro de cada fold externo, tres folds internos eligen `alpha` por rasgo
        a partir de sus predicciones OOF internas. Vocabulario, IDF y regresores
        se aprenden únicamente con los autores del entrenamiento correspondiente.
        El fold externo no decide parámetros. Se mantienen los mismos seeds.

        Para varias vistas, las características son una concatenación con pesos
        fijos: $x=[\sqrt{w_{words}}x_{words},\sqrt{w_{chars}}x_{chars}]$.
        Con ambas vistas se fija $w_{words}=w_{chars}=0.5$ **antes de evaluar**.
        No se reajustan pesos según el score externo ni se promedian predicciones.
        En una sola vista su peso es 1. No se renormaliza después de concatenar.

        La matriz de Gram de la concatenación es exactamente
        $K=\sum_v w_v K_v$. Esta equivalencia, contrastada numéricamente, evita
        materializar repetidamente las 400.000 columnas durante validación.
        Se ajustan cinco Ridge nuevos, con intercepto y máscaras por rasgo.
        Solo cuando todas las vistas de un autor tienen vector cero se usa su prior.
    ''')
    cells[10] = code('''
        pred_oof = np.full(y_train.shape, np.nan)
        asignaciones = np.zeros(len(y_train), dtype=int)
        alphas_por_fold, busqueda_interna = [], []
        with threadpool_limits(limits=N_HILOS):
            for fold in range(N_FOLDS):
                indices_train = np.flatnonzero(folds_train != fold)
                indices_validacion = np.flatnonzero(folds_train == fold)
                alpha_fold, scores_internos = choose_alphas_views(
                    conteos_por_vista, y_train, indices_train, ALPHAS, PESOS_VISTAS,
                    contextos_por_vista, CACHE_GRAM, min_df=MIN_DF,
                    max_features=MAX_FEATURES, n_splits=N_FOLDS_INTERNOS,
                    seed=SEMILLA + fold + 1, label=f'Externo {fold}')
                alphas_por_fold.append({'fold': fold, **dict(zip(RASGOS, alpha_fold))})
                for j, rasgo in enumerate(RASGOS):
                    for a, alpha in enumerate(ALPHAS):
                        busqueda_interna.append({'fold': fold, 'rasgo': rasgo,
                                                 'alpha': float(alpha),
                                                 'RMSE_interno': float(scores_internos[j, a])})
                K_fit, K_validacion, sin_caracteristicas, n_features, hits = multi_view_grams(
                    conteos_por_vista, indices_train, indices_validacion, PESOS_VISTAS,
                    contextos_por_vista, CACHE_GRAM, MIN_DF, MAX_FEATURES)
                pred_grid, _ = ridge_grid(K_fit, K_validacion, y_train[indices_train],
                                          sin_caracteristicas, ALPHAS)
                for j in range(len(RASGOS)):
                    a = int(np.flatnonzero(ALPHAS == alpha_fold[j])[0])
                    pred_oof[indices_validacion, j] = pred_grid[:, j, a]
                asignaciones[indices_validacion] += 1
                score_fold = rmse_by_trait(y_train[indices_validacion],
                                           pred_oof[indices_validacion]).mean()
                print(f'Externo {fold} terminado: RMSE medio {score_fold:.3f}; '
                      f'alphas {alpha_fold}', flush=True)
                del K_fit, K_validacion, pred_grid
        assert np.all(asignaciones == 1)
        assert np.isfinite(pred_oof).all()
        tabla_alphas = pd.DataFrame(alphas_por_fold)
        tabla_busqueda = pd.DataFrame(busqueda_interna)
        display(tabla_alphas.style.format({r: '{:.3g}' for r in RASGOS}).hide(axis='index'))
    ''')
    cells[11] = md('''
        ## 4. Ajuste final y predicción de test

        Después de cerrar OOF se eligen los alphas finales con tres folds sobre
        todo train, usando `SEMILLA + 10000`. Se reajustan los cinco regresores
        con las representaciones TF-IDF finales y los mismos pesos fijos.
        Se guardan todos los vectorizadores, coeficientes, interceptos y priors.
        Las etiquetas de test no se conocen ni se usan para elegir parámetros.
    ''')
    cells[12] = code('''
        with threadpool_limits(limits=N_HILOS):
            alpha_final, scores_finales = choose_alphas_views(
                conteos_por_vista, y_train, np.arange(len(y_train)), ALPHAS,
                PESOS_VISTAS, contextos_por_vista, CACHE_GRAM,
                min_df=MIN_DF, max_features=MAX_FEATURES, n_splits=N_FOLDS_INTERNOS,
                seed=SEMILLA + 10000, label='Ajuste final')
            K_final, K_test = final_view_grams(
                X_train_por_vista, X_test_por_vista, PESOS_VISTAS, contexto_final, CACHE_GRAM)
            X_final_train = combine_feature_blocks(
                [X_train_por_vista[v] for v in VISTAS], [PESOS_VISTAS[v] for v in VISTAS])
            X_final_test = combine_feature_blocks(
                [X_test_por_vista[v] for v in VISTAS], [PESOS_VISTAS[v] for v in VISTAS])
            modelo_final, pred_test = fit_final_ridge(
                X_final_train, X_final_test, y_train, alpha_final, gram=(K_final, K_test))
        modelo_final.update(kind=MODELO, vectorizers=vectorizadores,
                            view_order=VISTAS, view_weights=PESOS_VISTAS)
        tabla_alpha_final = pd.DataFrame({'rasgo': RASGOS, 'alpha': alpha_final})
        tabla_busqueda_final = pd.DataFrame([
            {'rasgo': rasgo, 'alpha': float(alpha), 'RMSE_interno': float(scores_finales[j, a])}
            for j, rasgo in enumerate(RASGOS) for a, alpha in enumerate(ALPHAS)
        ])
        display(tabla_alpha_final.style.format({'alpha': '{:.3g}'}).hide(axis='index'))
    ''')
    cells[16] = code('''
        save_results(SALIDA, MODELO, datos, pred_oof, pred_test, tablas,
                     config={'views': VISTAS, 'view_weights': PESOS_VISTAS,
                             'tfidf': {v: manifest_features['views'][v]['parameters'] for v in VISTAS},
                             'alpha_grid': ALPHAS.tolist(), 'inner_folds': N_FOLDS_INTERNOS,
                             'inner_seed_rule': 'SEMILLA + fold + 1',
                             'final_inner_seed': SEMILLA + 10000,
                             'final_alphas': alpha_final.tolist(),
                             'solver': 'exact centered dual Ridge', 'threads': N_HILOS,
                             'combination': 'fixed sqrt(weight) feature concatenation'},
                     model=modelo_final,
                     extra_tables={'alphas_por_fold': tabla_alphas,
                                   'busqueda_interna': tabla_busqueda,
                                   'alphas_finales': tabla_alpha_final,
                                   'busqueda_final': tabla_busqueda_final})
        display(pd.DataFrame(pred_test, columns=RASGOS)
                .assign(username=[a['username'] for a in datos['test']])
                [['username', *RASGOS]].head().round(3))
    ''')
    cells[17] = md('''
        ### Comparación bajo el mismo protocolo

        Se muestran los baselines anteriores y el actual, con los mismos
        autores, máscaras y folds. `delta_RMSE_vs_words` resta el score de
        palabras + Ridge al score de este modelo; un valor negativo favorece
        al modelo actual. Son comparaciones exploratorias, no scores de test.
    ''')
    comparison_filename = 'comparacion_todos_baselines.csv' if combined else 'comparacion_individuales.csv'
    cells[18] = code(f'''
        MODELOS_COMPARACION = {names!r}
        if all((ROOT / 'data/baselines' / nombre / 'metadata.json').exists()
               for nombre in MODELOS_COMPARACION):
            tabla_comparacion = compare_models(ROOT, MODELOS_COMPARACION)
            tabla_comparacion['delta_RMSE_vs_words'] = (
                tabla_comparacion[MODELO] - tabla_comparacion['tfidf_words_ridge'])
            tabla_comparacion.to_csv(ROOT / 'data/baselines/{comparison_filename}', index=False)
            display(tabla_comparacion.style.format({{
                c: '{{:.3f}}' for c in tabla_comparacion if c != 'rasgo'
            }}).hide(axis='index'))
        else:
            print('Ejecuta los notebooks anteriores para completar la comparación.')
    ''')
    return cells


def main():
    for filename, combined in (('03_baseline_tfidf_chars_ridge.ipynb', False),
                                ('04_baseline_tfidf_words_chars_ridge.ipynb', True)):
        path = ROOT / 'notebooks' / filename
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite an existing notebook: {path}')
        notebook = nbformat.v4.new_notebook(cells=lexical_cells(combined), metadata={
            'kernelspec': {'display_name': 'TECLIN - BIG FIVE (P5)',
                           'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
        })
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        print(path)


if __name__ == '__main__':
    main()
