#!/usr/bin/env python3
"""Create notebooks 08-12 with the same author-level protocol and result tables."""

from pathlib import Path

import nbformat

from baselines.create_notebooks import IMPORTS, PROTOCOL, md, code


ROOT = Path(__file__).resolve().parents[1]
CASES = [
    (8, 'roberta_ridge', 'RoBERTa aislado + Ridge', False, False),
    (9, 'late_fusion_tfidf_roberta', 'Late fusion por rasgo: TF-IDF completo + RoBERTa', False, True),
    (10, 'tfidf_words_chars_matched_ridge', 'TF-IDF + Ridge con los mismos bloques', True, False),
    (11, 'roberta_matched_ridge', 'RoBERTa + Ridge con los mismos bloques', True, False),
    (12, 'late_fusion_matched', 'Late fusion por rasgo con los mismos bloques', True, True),
]


def cells_for(number, model, title, matched, fusion):
    intro = f'# {number:02d} · {title}\n\nTECLIN - BIG FIVE (P5), corpus v2.'
    explanation = r'''
        ## Representación y variable del experimento

        RoBERTa permanece congelado. Se conserva el pooling anterior: media de
        la última capa por bloque, sin padding ni especiales; media uniforme de
        bloques y normalización L2 por autor. TF-IDF usa palabras/bigramas y
        `char_wb` 3–5, 200.000 características por vista, min_df=3, TF sublineal
        e IDF suavizado. Su concatenación mantiene pesos 0,5/0,5 y Ridge.

        El protocolo, etiquetas, autores, folds y grid de alpha permanecen
        iguales. Se ignoran etiquetas ausentes por rasgo y se mantienen los
        autores sin representación con su prior. No hay fine-tuning ni MIL.
    '''
    if matched:
        explanation += r'''

        **Control de información:** las dos vistas usan los mismos bloques
        seleccionados, identificados en `data/features_v2/matched_64x512/blocks.csv`.
        Se excluyen de ambas los fragmentos UTF-8 no reconstruibles y un bloque
        vacío; no se sustituyen bytes por caracteres de reemplazo. TF-IDF recibe
        el contenido decodificado exacto, con separadores especiales como saltos
        de línea. RoBERTa reutiliza los embeddings de esos mismos bloques.
        No se vuelve a inferir ni se cambia el pooling para este control.
        Se comparan 10/11/12 entre sí y 10 con 04 para aislar el presupuesto de texto.
    '''
    else:
        explanation += r'''

        TF-IDF conserva todo el historial limpio y RoBERTa hasta 64 bloques de
        512 tokens, como en los experimentos previos. 08 aísla RoBERTa; 09 cambia
        la combinación por concatenación a combinación de predicciones.
    '''
    if fusion:
        method = r'''
            ## Validación anidada de tres niveles

            Para cada fold externo, las etiquetas externas quedan reservadas.
            Dentro de su entrenamiento se generan tres folds **meta OOF**.
            En cada entrenamiento meta, otros tres folds eligen alpha por rasgo
            para cada base, reajustando vocabulario/IDF dentro de cada partición.
            Las predicciones meta OOF no han usado la etiqueta de ese autor ni
            siquiera para elegir su alpha. Sobre ellas se ajusta un único peso
            convexo por rasgo, ignorando etiquetas ausentes:

            $$\lambda_r=\mathrm{clip}_{[0,1]}\frac{
            \sum_u m_{ur}(p^R_{ur}-p^T_{ur})(y_{ur}-p^T_{ur})}{
            \sum_u m_{ur}(p^R_{ur}-p^T_{ur})^2},\quad
            \hat y_{ur}=(1-\lambda_r)p^T_{ur}+\lambda_r p^R_{ur}.$$

            Si ambas bases son idénticas se fija lambda=0. Los extremos permiten
            descartar cualquiera de las bases. No se aprende intercepto adicional.
            Después se reajustan las bases sobre todo el entrenamiento externo
            con el procedimiento anterior. Se comprueba que sus predicciones
            externas coinciden con los experimentos aislados: solo cambia la fusión.

            Para test se repite la calibración meta OOF con todo train y se usan
            los modelos finales de las bases. Los pesos nunca se ajustan con test
            ni con los resultados externos. Se guardan pesos por fold y finales,
            alphas y predicciones de calibración con sus índices para auditoría.
        '''
        left = 'tfidf_words_chars_matched_ridge' if matched else 'tfidf_words_chars_ridge'
        right = 'roberta_matched_ridge' if matched else 'roberta_ridge'
        execution = f'''
            base_tfidf, _, _, _ = lexical_inputs(datos)
            base_roberta, _, _, _ = neural_inputs(datos, matched={matched!r})
            resultado = run_late_fusion(
                MODELO, datos, [base_tfidf, base_roberta],
                [ROOT / 'data/baselines_v2/{left}', ROOT / 'data/baselines_v2/{right}'],
                n_jobs=3)
        '''
    else:
        method = '''
            ## Validación externa y ajuste final

            Tres folds internos eligen alpha por rasgo dentro de cada uno de
            los cinco folds externos. Se usan el grid y las semillas anteriores.
            El ajuste final selecciona alpha con tres folds sobre todo train.
            En TF-IDF, cada partición aprende su propio vocabulario e IDF.
            La solución Ridge dual con intercepto es la misma que en 01–07.
        '''
        preparation = 'lexical_inputs(datos)' if number == 10 else f'neural_inputs(datos, matched={matched!r})'
        execution = f'''
            base, X_train, X_test, assets = {preparation}
            resultado = run_single(MODELO, datos, base, X_train, X_test, assets)
        '''
    return [md(intro), md(PROTOCOL), code(IMPORTS),
            code('''
                from baselines.experiment_inputs import load_experiment_data, lexical_inputs, neural_inputs
                from baselines.late_fusion import run_single, run_late_fusion
            '''), md('## Datos y configuración'),
            code(f'''
                MODELO = {model!r}
                SALIDA = ROOT / 'data/baselines_v2' / MODELO
                datos = load_experiment_data(ROOT, matched={matched!r})
                y_train = datos['y_train']
                mask_train = datos['mask_train']
                folds_train = datos['folds_train']
                display(pd.DataFrame([{{'n_autores': len(y_train),
                                       'etiquetas_observadas': int(mask_train.sum()),
                                       'folds': N_FOLDS, 'semilla': SEMILLA}}]))
            '''), md(explanation), md(method), code(execution),
            md('## Resultados con el formato común'), code('''
                pred_oof = resultado['pred_oof']
                pred_test = resultado['pred_test']
                tablas = resultado['tables']
                show_results(tablas)
                for nombre, tabla in resultado['extra_tables'].items():
                    if nombre in ('pesos_por_fold', 'pesos_finales', 'alphas_por_fold', 'alphas_finales'):
                        print(nombre)
                        display(tabla.round(3))
            '''), md('## Exportación y reproducibilidad'), code('''
                save_results(SALIDA, MODELO, datos, pred_oof, pred_test, tablas,
                             config=resultado['config'], model=resultado['model'],
                             extra_tables=resultado['extra_tables'])
                display(pd.DataFrame(pred_test, columns=RASGOS)
                        .assign(username=[a['username'] for a in datos['test']])
                        [['username', *RASGOS]].head().round(3))
            ''')]


def main():
    paths = [(ROOT / 'notebooks/v2' / f'{number:02d}_{model}.ipynb', args)
             for args in CASES for number, model, *_ in [args]]
    if any(path.exists() for path, _ in paths):
        raise FileExistsError('Refusing to overwrite existing follow-up notebooks')
    for path, args in paths:
        cells = cells_for(*args)
        for cell in cells:
            if cell.cell_type == 'code':
                compile(cell.source, str(path), 'exec')
        nb = nbformat.v4.new_notebook(cells=cells, metadata={
            'kernelspec': {'display_name': 'TECLIN - BIG FIVE (P5)', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'}, 'corpus_version': 2})
        nbformat.validate(nb)
        nbformat.write(nb, path)
        print(path)


if __name__ == '__main__':
    main()
