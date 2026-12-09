#!/usr/bin/env python3
"""Create the uniform-head control and the matched linear-attention notebook."""

import nbformat

from baselines.create_notebooks import ROOT, IMPORTS, PROTOCOL, md, code


def cells_for(attention):
    number = 15 if attention else 14
    model = 'mil_trait_attention_linear' if attention else 'mil_mean_linear'
    title = 'Atención lineal independiente por rasgo' if attention else 'Control: media uniforme y cabeza lineal'
    cells = [md(f'# {number:02d} · {title}\n\nTECLIN - BIG FIVE (P5), corpus v2.'),
             md(PROTOCOL), code(IMPORTS), code('''
                 from baselines.experiment_inputs import load_experiment_data
                 from baselines.mil import load_mil_bags, TRAINING, QUERY_L2
                 from baselines.mil_experiment import run_mil_experiment
             '''), md('## Datos y controles'), code(f'''
                 ATENCION = {attention!r}
                 MODELO = {model!r}
                 SALIDA = ROOT / 'data/baselines_v2' / MODELO
                 datos = load_experiment_data(ROOT)
                 y_train = datos['y_train']
                 mask_train = datos['mask_train']
                 folds_train = datos['folds_train']
                 bolsas = load_mil_bags(datos, device='cuda')
                 print('Autores:', len(y_train), 'Etiquetas observadas:', int(mask_train.sum()))
                 print('Forma de las bolsas:', tuple(bolsas['bags'].shape))
                 print('Entrenamiento:', TRAINING, 'L2 consultas:', QUERY_L2 if ATENCION else (0.0,))
             '''), md(r'''
                 ## Una sola diferencia: aprender o fijar la atención

                 Se usan los mismos 64 bloques originales, sin la máscara UTF-8
                 del control compartido. RoBERTa está congelado: solo se leen
                 sus embeddings guardados, sin nueva inferencia del encoder.
                 Los vectores de bloque conservan su magnitud original.

                 Para cada rasgo r, a_b,r = softmax_b(q_r^T h_b). Se agrega
                 z_r = L2(sum_b a_b,r h_b) y se aplica una cabeza afín independiente.
                 No hay MLP, proyecciones aprendidas de keys/values ni dropout.
                 En 14 las consultas q_r quedan fijas en cero; en 15 se aprenden.
                 Ambas parten de atención uniforme y de idénticas cabezas Ridge,
                 calculadas exclusivamente con sus autores de entrenamiento.

                 Las cabezas se parametrizan como mu_r + 100(w_r^T z_r + b_r).
                 La escala 100 es fija, compartida y no se aprende con datos.
                 Se optimiza la suma por rasgo de MSE normalizado +
                 alpha_r/n_r * ||w_r||² + lambda_r * ||q_r||², sin penalizar el bias.
                 Esta escala conserva el óptimo Ridge de la cabeza uniforme.
                 Los NaN se ignoran por rasgo; 0 sigue siendo válido.

                 Ambos modelos usan Adam full-batch con igual learning rate,
                 epsilon, precisión float32 y algoritmos deterministas; TF32
                 está desactivado. Los autores vacíos entran como vectores cero
                 en el ajuste de cabeza y reciben el prior en evaluación,
                 como en Ridge. Se entrenan 3.845 parámetros en el control y
                 7.685 en atención; el encoder tiene cero parámetros entrenables.
             '''), md('''
                 ## Selección interna y parada temprana

                 Cada uno de los cinco folds externos reserva sus etiquetas.
                 Tres folds internos evalúan el mismo grid de alpha anterior.
                 En atención se cruzan con L2 de consultas 0,1 / 0,01 / 0,001;
                 en el control las consultas permanecen en cero.

                 Cada ajuste interno incluye epoch=0 y guarda el mejor estado
                 por rasgo según RMSE interno, con mejora mínima 0,001,
                 paciencia 20 y máximo 200 épocas. Las configuraciones se
                 entrenan vectorizadas pero son independientes, sin compartir
                 parámetros ni gradientes. Los tests contrastan el vectorizado
                 con entrenamientos separados.

                 Se elige una configuración por rasgo concatenando sus
                 predicciones internas. El refit usa todo el entrenamiento
                 externo durante la mediana de las tres mejores épocas
                 internas por rasgo. No usa sus etiquetas externas para parar.
                 Test repite esta selección dentro de todo train.
                 Se guardan particiones, selección, curvas internas, refits,
                 modelos por fold y pesos de atención OOF/test.
             '''), code('resultado = run_mil_experiment(ROOT, datos, bolsas, ATENCION)'),
             md('## Resultados con el formato común'), code('''
                 tablas = resultado['tables']
                 show_results(tablas)
                 print('Selección por rasgo y fold')
                 display(resultado['selection'].round(3))
                 print('Diagnóstico de concentración de la atención')
                 display(pd.read_csv(SALIDA / 'diagnostico_atencion.csv').round(3))
                 print('Ajuste train / evaluación externa; no se usa para seleccionar parámetros')
                 display(pd.read_csv(SALIDA / 'ajuste_por_fold.csv').round(3))
             '''), md('''
                 ## Exportación y reproducibilidad

                 Se conservan las cuatro tablas, predicciones, modelo final y
                 modelos por fold. `attention_oof.npy` y `attention_test.npy`
                 contienen autor × slot de bloque × rasgo, con cero en padding.
                 Los slots se identifican con `data/features_v2/mil_64/bag_block_indices.npy`.
                 Los pesos son diagnósticos del modelo, no relevancias psicológicas
                 ni explicaciones causales. Los datos originales se conservan.
             '''), code('''
                 print('Resultados:', SALIDA)
                 print('Firma del experimento:', resultado['model_name'])
                 display(pd.read_csv(SALIDA / 'pred_test.csv').head().round(3))
             ''')]
    if attention:
        cells += [md('## Comparación con el control y las referencias anteriores'), code('''
            from baselines.mil_reporting import export_mil_comparison
            from IPython.display import Image
            comparacion = export_mil_comparison(ROOT)
            display(comparacion['summary'].round(3))
            display(comparacion['traits'].round(3))
            display(Image(filename=str(comparacion['plot'])))
        ''')]
    return model, number, cells


def main():
    cases = [cells_for(False), cells_for(True)]
    paths = [ROOT / 'notebooks/v2' / f'{n:02d}_{name}.ipynb' for name, n, _ in cases]
    if any(path.exists() for path in paths):
        raise FileExistsError('Refusing to overwrite existing MIL notebooks')
    for path, (_, _, cells) in zip(paths, cases):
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
