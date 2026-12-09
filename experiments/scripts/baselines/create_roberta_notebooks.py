#!/usr/bin/env python3
"""Create the three requested frozen RoBERTa + lexical Ridge notebooks."""

from pathlib import Path

import nbformat

from baselines.create_lexical_notebooks import lexical_cells
from baselines.create_notebooks import md, code


ROOT = Path(__file__).resolve().parents[1]


def neural_cells(lexical_views, number):
    cells = lexical_cells(combined=len(lexical_views) == 2)
    model = 'roberta_' + '_'.join(lexical_views) + '_ridge'
    views = ['roberta', *lexical_views]
    weights = {'roberta': 0.5, **{view: 0.5 / len(lexical_views) for view in lexical_views}}
    names = ['media', 'tfidf_words_ridge', 'tfidf_chars_ridge', 'tfidf_words_chars_ridge']
    neural_names = ['roberta_words_ridge', 'roberta_chars_ridge', 'roberta_words_chars_ridge']
    names.extend(neural_names[:number-4])
    title = ' + '.join({'roberta': 'RoBERTa', 'words': 'palabras', 'chars': 'caracteres'}[v] for v in views)
    cells[0] = md(f'# {number:02d} · {title} + Ridge\n\nTECLIN - BIG FIVE (P5). '
                  'Encoder congelado y la misma validación anidada, notación y tablas de los baselines anteriores.')
    cells[3] = code('''
        import json
        import joblib
        from scipy import sparse
        from threadpoolctl import threadpool_limits
        from baselines.common import compare_models, rmse_by_trait
        from baselines.lexical import (load_word_counts, load_char_counts,
                                       combine_feature_blocks, ridge_grid, fit_final_ridge)
        from baselines.neural import (load_roberta, fusion_grams, choose_alphas_fusion,
                                      final_fusion_grams)
        from features.roberta import extract_embeddings
        from features.tfidf import fingerprint
    ''')
    cells[5] = code(f'''
        MODELO = {model!r}
        VISTAS = {views!r}
        VISTAS_LEXICAS = {lexical_views!r}
        PESOS_VISTAS = {weights!r}
        SALIDA = ROOT / 'data/baselines' / MODELO
        FEATURES_FINALES = ROOT / 'data/features/tfidf_full'
        FEATURES_ROBERTA = ROOT / 'data/features/roberta_frozen'
        CACHE_GRAM = ROOT / 'data/features/tfidf_gram_cache'
        MAX_FEATURES = 200_000
        MIN_DF = 3
        N_FOLDS_INTERNOS = 3
        ALPHAS = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
        N_HILOS = 4
        print('Vistas:', VISTAS, 'Pesos fijos:', PESOS_VISTAS)
        print('Alphas candidatos:', ALPHAS)
    ''')
    cells[7] = md(r'''
        ### Extracción compartida de RoBERTa y representaciones léxicas

        Se usa **FacebookAI/roberta-base**, revisión fija
        `e2da8e2f811d1448a5b465c236feacd80ffbac7b`, con pesos congelados,
        dropout desactivado y sin adaptación con nuestras etiquetas.
        [Ficha del modelo general](https://huggingface.co/FacebookAI/roberta-base).

        El texto limpio conserva mayúsculas y puntuación. Se tokeniza todo el
        historial para formar bloques de hasta 512 tokens, incluidos BOS/EOS:
        los posts cortos se empaquetan con separadores EOS y los largos se
        dividen sin descartar su final. Se seleccionan hasta 64 bloques por
        autor mediante prioridades pseudoaleatorias, semilla `20261125`.
        La selección no utiliza etiquetas ni supuestos sobre cronología.

        Por bloque se promedia la última capa excluyendo tokens especiales y
        padding. Por autor se promedian uniformemente sus bloques seleccionados
        y se normaliza L2. Los autores sin bloques reciben el vector cero.
        Los embeddings de 768 dimensiones se calculan **una sola vez** y se
        comparten entre los tres notebooks. Hay checkpoints por autor.

        Esta representación puede precomputarse fuera de los folds porque
        tanto el encoder como el muestreo y la normalización por fila son
        independientes de las etiquetas y de estadísticas entre autores.
        No se aplica PCA ni escalado aprendido globalmente. Los TF-IDF sí
        reajustan vocabulario e IDF dentro de cada partición, como antes.
    ''')
    cells[8] = code('''
        inicio = time.perf_counter()
        manifest_path = FEATURES_ROBERTA / 'manifest.json'
        if not manifest_path.exists() or not json.loads(manifest_path.read_text()).get('complete'):
            extract_embeddings(device='cuda', batch_size=64)
        encoder = load_roberta(datos, FEATURES_ROBERTA)
        conteos_por_vista, contextos_por_vista = {}, {}
        X_train_por_vista = {'roberta': sparse.csr_matrix(encoder['train'])}
        X_test_por_vista = {'roberta': sparse.csr_matrix(encoder['test'])}
        vectorizadores = {}
        manifest_features = json.loads((FEATURES_FINALES / 'manifest.json').read_text())
        contexto_final = fingerprint(FEATURES_FINALES / 'manifest.json')
        for vista in VISTAS_LEXICAS:
            cache = ROOT / 'data/features' / ('raw_word_counts' if vista == 'words' else 'raw_char_counts')
            cargar = load_word_counts if vista == 'words' else load_char_counts
            conteos_por_vista[vista] = cargar(datos, cache)
            contextos_por_vista[vista] = json.loads((cache / 'metadata.json').read_text())['signature']
            assert contextos_por_vista[vista]['sources'] == manifest_features['sources']
            X_train_por_vista[vista] = sparse.load_npz(FEATURES_FINALES / vista / 'X_train.npz')
            X_test_por_vista[vista] = sparse.load_npz(FEATURES_FINALES / vista / 'X_test.npz')
            vectorizadores[vista] = joblib.load(FEATURES_FINALES / vista / 'vectorizer.joblib')
        display(pd.DataFrame([{
            'representacion': 'RoBERTa congelado', 'train': str(encoder['train'].shape),
            'test': str(encoder['test'].shape), 'bloques_maximos_por_autor': 64,
            'tokens_maximos_por_bloque': 512,
            'bloques_extraidos': encoder['manifest']['blocks'],
            'GPU': encoder['manifest']['signature']['gpu'],
            'precision': encoder['manifest']['signature']['dtype'],
        }]))
    ''')
    cells[9] = md(r'''
        ## 3. Validación externa por autor y selección interna de alpha

        RoBERTa recibe los textos. Sus embeddings y los TF-IDF se combinan en
        los cinco regresores Ridge, con el mismo objetivo e intercepto:

        $$\min_{w_r,b_r}\sum_{u\in train:m_{u,r}=1}
        (y_{u,r}-x_u^\top w_r-b_r)^2+\alpha_r\|w_r\|_2^2.$$

        Se mantiene fija la jerarquía $x=[\sqrt{0.5}E,\sqrt{0.5}L]$.
        $E$ es RoBERTa y $L$ es la representación léxica: palabras, caracteres
        o su concatenación $[\sqrt{0.5}W,\sqrt{0.5}C]$. Por tanto, en la
        variante triple los pesos son 0,5 para RoBERTa y 0,25 para cada bloque
        léxico. El peso de RoBERTa permanece igual en las tres comparaciones.
        Los pesos están fijados antes de evaluar; no se eligen con OOF externo.

        El kernel de la concatenación es la suma ponderada de los kernels.
        Los kernels de embeddings pueden dividirse por filas porque la
        representación está congelada y no aprende estadísticas del conjunto.
        Los kernels TF-IDF se calculan con su vocabulario/IDF propios de cada
        partición. Tres folds internos eligen alpha por rasgo y cinco folds
        externos producen OOF. Las etiquetas ausentes se ignoran por rasgo.
        Si todas las vistas son cero, se predice el prior del entrenamiento.
    ''')
    cells[10] = code('''
        pred_oof = np.full(y_train.shape, np.nan)
        asignaciones = np.zeros(len(y_train), dtype=int)
        alphas_por_fold, busqueda_interna = [], []
        with threadpool_limits(limits=N_HILOS):
            for fold in range(N_FOLDS):
                indices_train = np.flatnonzero(folds_train != fold)
                indices_validacion = np.flatnonzero(folds_train == fold)
                alpha_fold, scores_internos = choose_alphas_fusion(
                    encoder, conteos_por_vista, y_train, indices_train, ALPHAS,
                    PESOS_VISTAS, contextos_por_vista, CACHE_GRAM,
                    min_df=MIN_DF, max_features=MAX_FEATURES,
                    n_splits=N_FOLDS_INTERNOS, seed=SEMILLA + fold + 1, label=f'Externo {fold}')
                alphas_por_fold.append({'fold': fold, **dict(zip(RASGOS, alpha_fold))})
                for j, rasgo in enumerate(RASGOS):
                    for a, alpha in enumerate(ALPHAS):
                        busqueda_interna.append({'fold': fold, 'rasgo': rasgo,
                                                 'alpha': float(alpha),
                                                 'RMSE_interno': float(scores_internos[j, a])})
                K_fit, K_validacion, sin_caracteristicas, n_features, hits = fusion_grams(
                    encoder, conteos_por_vista, indices_train, indices_validacion,
                    PESOS_VISTAS, contextos_por_vista, CACHE_GRAM, MIN_DF, MAX_FEATURES)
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
    cells[12] = code('''
        with threadpool_limits(limits=N_HILOS):
            alpha_final, scores_finales = choose_alphas_fusion(
                encoder, conteos_por_vista, y_train, np.arange(len(y_train)),
                ALPHAS, PESOS_VISTAS, contextos_por_vista, CACHE_GRAM,
                min_df=MIN_DF, max_features=MAX_FEATURES, n_splits=N_FOLDS_INTERNOS,
                seed=SEMILLA + 10000, label='Ajuste final')
            K_final, K_test = final_fusion_grams(
                encoder, {v: X_train_por_vista[v] for v in VISTAS_LEXICAS},
                {v: X_test_por_vista[v] for v in VISTAS_LEXICAS},
                PESOS_VISTAS, contexto_final, CACHE_GRAM)
            X_final_train = combine_feature_blocks(
                [X_train_por_vista[v] for v in VISTAS], [PESOS_VISTAS[v] for v in VISTAS])
            X_final_test = combine_feature_blocks(
                [X_test_por_vista[v] for v in VISTAS], [PESOS_VISTAS[v] for v in VISTAS])
            modelo_final, pred_test = fit_final_ridge(
                X_final_train, X_final_test, y_train, alpha_final, gram=(K_final, K_test))
        modelo_final.update(kind=MODELO, vectorizers=vectorizadores,
                            view_order=VISTAS, view_weights=PESOS_VISTAS,
                            encoder_manifest=encoder['manifest'])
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
                             'tfidf': {v: manifest_features['views'][v]['parameters'] for v in VISTAS_LEXICAS},
                             'roberta': encoder['manifest']['signature'],
                             'alpha_grid': ALPHAS.tolist(), 'inner_folds': N_FOLDS_INTERNOS,
                             'inner_seed_rule': 'SEMILLA + fold + 1',
                             'final_inner_seed': SEMILLA + 10000,
                             'final_alphas': alpha_final.tolist(),
                             'solver': 'exact centered dual Ridge', 'threads': N_HILOS,
                             'combination': 'fixed hierarchical sqrt(weight) feature concatenation'},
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

        Se comparan métricas OOF con los mismos autores, máscaras y folds.
        `delta_RMSE_vs_words` resta la referencia de palabras + Ridge.
        Cuando están disponibles los dos modelos, `delta_RMSE_vs_roberta_words`
        compara la variante actual con RoBERTa + palabras: negativo favorece
        al modelo actual. La comparación triple mantiene el peso de RoBERTa.
        Son comparaciones exploratorias, no resultados del test final.
    ''')
    cells[18] = code(f'''
        MODELOS_COMPARACION = {names!r}
        disponibles = [nombre for nombre in MODELOS_COMPARACION
                       if (ROOT / 'data/baselines' / nombre / 'metadata.json').exists()]
        tabla_comparacion = compare_models(ROOT, disponibles)
        tabla_comparacion['delta_RMSE_vs_words'] = (
            tabla_comparacion[MODELO] - tabla_comparacion['tfidf_words_ridge'])
        if 'roberta_words_ridge' in tabla_comparacion:
            tabla_comparacion['delta_RMSE_vs_roberta_words'] = (
                tabla_comparacion[MODELO] - tabla_comparacion['roberta_words_ridge'])
        tabla_comparacion.to_csv(SALIDA / 'comparacion.csv', index=False)
        if MODELO == 'roberta_words_chars_ridge':
            tabla_comparacion.to_csv(ROOT / 'data/baselines/comparacion_roberta.csv', index=False)
        display(tabla_comparacion.style.format({{
            c: '{{:.3f}}' for c in tabla_comparacion if c != 'rasgo'
        }}).hide(axis='index'))
    ''')
    return cells


def main():
    cases = [(5, ['words']), (6, ['chars']), (7, ['words', 'chars'])]
    for number, views in cases:
        filename = f'{number:02d}_roberta_{"_".join(views)}_ridge.ipynb'
        path = ROOT / 'notebooks' / filename
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite an existing notebook: {path}')
        notebook = nbformat.v4.new_notebook(cells=neural_cells(views, number), metadata={
            'kernelspec': {'display_name': 'TECLIN - BIG FIVE (P5)',
                           'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
        })
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        print(path)


if __name__ == '__main__':
    main()
