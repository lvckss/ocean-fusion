#!/usr/bin/env python3
"""Create the block-budget curve notebook without replacing existing notebooks."""

import nbformat

from baselines.create_notebooks import ROOT, IMPORTS, PROTOCOL, md, code


def main():
    path = ROOT / 'notebooks/v2/13_roberta_block_budget_curve.ipynb'
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    cells = [
        md('# 13 · RoBERTa + Ridge: curva de bloques por autor\n\nTECLIN - BIG FIVE (P5), corpus v2.'),
        md(PROTOCOL), code(IMPORTS),
        code('''
            from baselines.block_curve import BUDGETS, run_curve
            from baselines.experiment_inputs import load_experiment_data
            from IPython.display import Image
        '''),
        md('''## Variable y controles

            Se evalúan **8, 16, 32 y 64 bloques máximos por autor**, prefijados.
            Los subconjuntos son anidados según la prioridad BLAKE2b original;
            no se toman los primeros bloques del CSV ni se usa ninguna etiqueta
            para seleccionarlos. Si un autor dispone de menos de K bloques, se
            conservan todos. Los autores sin bloques permanecen en la evaluación.

            Se reutilizan los vectores float32 sin normalización por bloque.
            La agregación sigue siendo media uniforme y L2 por autor; RoBERTa
            permanece congelado. Se usan los bloques originales, sin aplicar
            la máscara UTF-8 del control de texto compartido 10–12.

            Se mantienen las mismas particiones y semillas, el grid de alpha,
            los tres folds internos y el solver Ridge. 64 reproduce bit a bit
            las representaciones del notebook 08 y reutiliza sus resultados,
            sin volver a entrenarlo. No se repite inferencia del encoder.

            La curva es exploratoria: no se elige K con los folds externos ni
            se presenta el mínimo de la curva como score independiente de una
            selección de presupuesto. Elegir K para un modelo futuro requeriría
            incluirlo en su validación interna.
        '''),
        code('''
            datos = load_experiment_data(ROOT)
            y_train = datos['y_train']
            mask_train = datos['mask_train']
            folds_train = datos['folds_train']
            PRESUPUESTOS = BUDGETS
            SALIDA = ROOT / 'data/baselines_v2/roberta_blocks_curve'
            print('Presupuestos:', PRESUPUESTOS)
            print('Autores:', len(y_train), 'Etiquetas observadas:', int(mask_train.sum()))
        '''),
        md('## Preparación, validación anidada y exportación por presupuesto'),
        code('resultado = run_curve(ROOT, PRESUPUESTOS)'),
        md('''## Resultados con el formato común

            Resumen, RMSE por rasgo, por fold y por disponibilidad de texto.
            La columna delta resta el score de 64 bloques: negativo mejora.
            La población y las máscaras son iguales en los cuatro puntos.
        '''),
        code('''
            tablas = resultado['tables']
            show_results(tablas)
            print('Presupuesto efectivo de texto')
            display(resultado['coverage'].round(3))
            print('Diagnóstico en grupos fijos según disponibilidad original de bloques')
            display(resultado['subgroups'].round(3))
        '''),
        md('''## Curva y archivos

            La figura muestra el RMSE OOF medio y el cambio por rasgo respecto
            a 64 bloques. No se añaden intervalos de confianza derivados de la
            dispersión entre folds. Los resultados por fold se exportan como
            diagnóstico. La línea TF-IDF usa todo su historial y es una referencia.

            Se guardan PNG, SVG y PDF, las tablas, las selecciones por bloque,
            modelos y predicciones de cada presupuesto y un ZIP de la curva.
            El tiempo de los ajustes depende de la caché; no es una medición
            de coste de inferencia del encoder a distintos presupuestos.
        '''),
        code('''
            display(Image(filename=str(resultado['plots']['png'])))
            print('Archivos:', resultado['output_dir'])
            display(pd.read_csv(SALIDA / 'curva_resumen.csv').round(3))
        '''),
    ]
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
