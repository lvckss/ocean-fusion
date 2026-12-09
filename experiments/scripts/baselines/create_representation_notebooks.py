#!/usr/bin/env python3
"""Create fixed-statistic, post-context and residual-diagnostic notebooks."""

import nbformat

from baselines.create_notebooks import ROOT, IMPORTS, PROTOCOL, md, code


CASES = [
    (16, 'roberta_mean_std_ridge', 'RoBERTa: media + desviación típica de los mismos 64 bloques'),
    (17, 'roberta_individual_posts_ridge', 'RoBERTa: publicaciones independientes completas'),
    (18, 'roberta_packed_posts_ridge', 'Control de contexto: mismos posts empaquetados, media por post'),
    (19, 'roberta_packed_blocks_ridge', 'Control de agregación: mismos posts empaquetados, media por bloque'),
]


def cells_for(number, model, title):
    description = '''
        ## Variable y controles

        Encoder general congelado, mismo corpus v2, mismos autores y máscaras,
        cinco folds externos, tres internos, mismas semillas y mismo grid Ridge.
        Las representaciones por autor no utilizan etiquetas ni estadísticas
        entre autores. Se conserva el prior para vectores cero.
    '''
    if number == 16:
        description += '''

        Se reutilizan exactamente los 58.259 vectores de bloque originales.
        Se concatenan su media y desviación típica poblacional (ddof=0), sin
        normalizar cada bloque, y después se aplica L2 conjunto por autor.
        La salida tiene 1.536 dimensiones. Un único bloque tiene desviación
        cero; sin bloques, el vector completo es cero. No hay nueva inferencia.
        La referencia 08 usa media + L2 sobre esos mismos bloques.
    '''
    else:
        description += '''

        Se seleccionan hasta 64 publicaciones completas por autor mediante hash
        de semilla, autor e ID original, sin etiquetas. Es un presupuesto de
        posts, distinto de 64 bloques; no se atribuye la diferencia frente a 08
        exclusivamente al contexto. Los posts largos se dividen sin descartar
        su final. Las tres variantes usan exactamente los mismos tokens de
        contenido, con identidad y orden verificados por post mediante hashes.

        17 codifica cada post por separado; si es largo, combina sus fragmentos
        ponderando por tokens. 18 codifica ese mismo contenido empaquetado en
        ventanas arbitrarias de 512 tokens, recupera cada post de sus segmentos
        y conserva la media uniforme por post. 17 frente a 18 cambia solo la
        disposición del contexto. 19 reutiliza la misma inferencia empaquetada
        de 18 y cambia únicamente la agregación a media uniforme por bloque.

        El pooling de tokens excluye padding y especiales, acumula en float64
        y conserva vectores individuales de contextos y posts sin normalizar.
        Tras la media por autor se aplica L2. No hay atención ni fine-tuning.
    '''
    return [md(f'# {number:02d} · {title}\n\nTECLIN - BIG FIVE (P5), corpus v2.'),
            md(PROTOCOL), code(IMPORTS), code('''
                from baselines.experiment_inputs import load_experiment_data
                from baselines.representation_models import run_representation
            '''), md(description), code(f'''
                MODELO = {model!r}
                SALIDA = ROOT / 'data/baselines_v2' / MODELO
                datos = load_experiment_data(ROOT)
                y_train = datos['y_train']
                mask_train = datos['mask_train']
                folds_train = datos['folds_train']
                resultado = run_representation(ROOT, datos, MODELO)
            '''), md('## Resultados con el formato común'), code('''
                tablas = resultado['tables']
                show_results(tablas)
                print('Regularización por fold')
                display(pd.read_csv(SALIDA / 'alphas_por_fold.csv').round(3))
                print('Regularización final')
                display(pd.read_csv(SALIDA / 'alphas_finales.csv').round(3))
            '''), md('## Exportación'), code('''
                print('Modelos, predicciones, tablas y metadatos:', SALIDA)
                display(pd.read_csv(SALIDA / 'pred_test.csv').head().round(3))
            ''')]


def diagnostic_cells():
    return [md('# 20 · Diagnóstico de información y representación\n\nTECLIN - BIG FIVE (P5), corpus v2.'),
            code(IMPORTS), md('''
                Se reúnen experimentos existentes sin volver a entrenarlos.
                Los residuos son y − predicción OOF externa; se ignoran etiquetas
                ausentes por rasgo. La referencia TF-IDF usa palabras + caracteres.
                Se calculan Pearson y Spearman, tanto con TF-IDF completo como
                con el control de texto compartido. Se separan autores con texto
                para que los priors idénticos de autores vacíos no oculten el patrón.

                Una correlación alta de residuos no demuestra que las representaciones
                sean iguales: ambos modelos pueden dejar sin explicar mucha variación
                del objetivo. Se incluye también correlación de predicciones y sesgos.
                Estas correlaciones no se utilizan para ajustar pesos de fusión.

                La disponibilidad natural se mide con bloques candidatos antes del
                límite de 64. Sus estratos contienen autores y distribuciones de
                etiquetas diferentes: son diagnósticos descriptivos, no una prueba
                causal de que más texto mejore el score. La curva de presupuestos
                del notebook 13 sí conserva la población entre puntos.
            '''), code('''
                from baselines.representation_diagnostics import export_diagnostics
                diagnostico = export_diagnostics(ROOT)
                print('RMSE RoBERTa por rasgo')
                display(diagnostico['traits'].round(3))
                print('Residuos: toda la población')
                display(diagnostico['correlations'].query("grupo == 'todos'").round(3))
                print('Disponibilidad de bloques: grupos fijos por modelo')
                display(diagnostico['availability'].round(3))
            '''), md('## Comparación de representaciones con contenido controlado'), code('''
                from baselines.representation_reporting import export_representation_report
                from IPython.display import Image
                informe = export_representation_report(ROOT)
                display(informe['summary'].round(3))
                display(informe['comparisons'].round(3))
                display(Image(filename=str(informe['plot'])))
                print('Archivos:', informe['output_dir'])
            ''')]


def main():
    cases = [(ROOT / 'notebooks/v2' / f'{n:02d}_{name}.ipynb', cells_for(n, name, title))
             for n, name, title in CASES]
    cases.append((ROOT / 'notebooks/v2/20_representation_diagnostics.ipynb', diagnostic_cells()))
    if any(path.exists() for path, _ in cases):
        raise FileExistsError('Refusing to overwrite representation notebooks')
    for path, cells in cases:
        for cell in cells:
            if cell.cell_type == 'code':
                compile(cell.source, str(path), 'exec')
        nb = nbformat.v4.new_notebook(cells=cells, metadata={
            'kernelspec': {'display_name': 'TECLIN - BIG FIVE (P5)', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'}, 'corpus_version': 2})
        nbformat.validate(nb); nbformat.write(nb, path); print(path)


if __name__ == '__main__':
    main()
