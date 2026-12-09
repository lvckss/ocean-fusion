"""Create the v3 reproduction, ablation, paired-stability and held-out SHAP series."""

import nbformat

from baselines.create_notebooks import ROOT, IMPORTS, PROTOCOL, md, code

DESIGN='''
    ## Diseño fijado

    Corpus v3: un filtro común excluye solo resultados explícitos Big Five,
    incluidas listas numéricas y autoinformes SLOAN. Mantiene MBTI y eneagrama,
    también sus autoinformes. Se retiran 25 posts: 21 train y 4 test, en 16 autores.
    Los cuerpos conservados, IDs y orden coinciden con v2. Los autores, etiquetas,
    máscaras y folds se mantienen. El original `features/estilo.py` sigue intacto.

    Cinco folds externos y tres internos, con semilla 20261125 y las mismas
    fórmulas anteriores. Alpha y parámetros CatBoost se seleccionan por rasgo
    usando únicamente el entrenamiento. CatBoost usa 300 árboles, learning rate
    0,05, profundidad 2/4 y L2 3/30, CPU y semillas fijas. No usa early stopping
    externo. El TF-IDF reajusta vocabulario e IDF dentro de cada entrenamiento.

    La fusión original conserva la selección interna de las cinco familias v2;
    la calibración meta contiene su propia CV de tres folds para esa selección
    y para parámetros/escalado. Los pesos convexos por rasgo se aprenden de OOF
    meta. Las fusiones por grupos usan familias fijadas de antemano y el mismo
    anidamiento para sus parámetros y pesos. No se eligen columnas con SHAP ni
    se elige una variante con los resultados externos para presentar otro score.

    Los resultados v2 se preservan. Las cuatro tablas comunes y las predicciones
    están en `data/baselines_v3/<modelo>/`; se guardan los modelos externos para
    comprobar y explicar predicciones de autores que no participaron en su ajuste.
'''
SETUP='''
    from baselines.estilo_v3 import context, run_single, run_baseline, run_selector, run_fusion
    from baselines.estilo_v3_suite import MODELS, FIXED85
    ctx = context(ROOT)
    datos = ctx['data']
    y_train = datos['y_train']
    mask_train = datos['mask_train']
    folds_train = datos['folds_train']
'''


def build(number,title,description,execution):
    return [md(f'# {number:02d} · {title}\n\nTECLIN - BIG FIVE (P5), corpus v3.'),
            md(PROTOCOL.replace('ambos notebooks','esta serie')),md(DESIGN),code(IMPORTS),code(SETUP),md(description),code(execution)]


def cases():
    output=[]
    output.append(('01_baselines_corpus_corregido.ipynb',build(1,'Reproducción de baselines con el corpus corregido',
        'Se reproduce la media, los tres TF-IDF y las cinco familias manuales aisladas. Los grids y el extractor original se conservan; cambia el corpus.', '''
        for MODELO in ['media', 'tfidf_words_ridge', 'tfidf_chars_ridge', 'tfidf_words_chars_ridge']:
            resultado = run_baseline(ctx, MODELO)
            show_results(resultado['tables'])
        for MODELO in ['estilo_writing19_ridge', 'estilo_lexical66_ridge', 'estilo_all85_ridge', 'estilo_all85_catboost', 'estilo_all85_svr_rbf']:
            resultado = run_single(ctx, MODELO)
            show_results(resultado['tables'])
        ''')))
    output.append(('02_fusion_original_anidada.ipynb',build(2,'Reproducción de selección interna y fusión original',
        'La selección de familia se realiza dentro de cada entrenamiento externo y meta. No se selecciona CatBoost por el ranking externo. Los pesos finales para test difieren de los pesos de cada fold OOF.', '''
        seleccionado = run_selector(ctx)
        show_results(seleccionado['tables'])
        resultado = run_fusion(ctx)
        show_results(resultado['tables'])
        SALIDA = ROOT / 'data/baselines_v3/late_fusion_tfidf_estilo'
        display(pd.read_csv(SALIDA / 'pesos_por_fold.csv').round(3))
        display(pd.read_csv(SALIDA / 'pesos_finales.csv').round(3))
        display(pd.read_csv(ROOT / 'data/baselines_v3/estilo_selected_nested/seleccion_familia_por_fold.csv').round(3))
        ''')))
    output.append(('03_catboost_ablaciones.ipynb',build(3,'CatBoost: escritura, léxico y columnas MBTI',
        'Se evalúan 19, 66 y 85 columnas con el mismo algoritmo y grid. El control de 76 conserva las 19 estadísticas y elimina solo las nueve columnas MBTI. El control de 57 aplica la misma eliminación al bloque léxico. El texto sigue incluyendo conversaciones/autoinformes MBTI.', '''
        for MODELO in ['estilo_writing19_catboost', 'estilo_lexical66_catboost', 'estilo_all85_catboost', 'estilo_all76_no_mbti_catboost', 'estilo_lexical57_no_mbti_catboost']:
            resultado = run_single(ctx, MODELO)
            show_results(resultado['tables'])
        ''')))
    output.append(('04_correcciones_extractor.ipynb',build(4,'Correcciones controladas sin ampliar el extractor',
        '''Se preservan las 85 columnas y el diccionario original. Se comparan:

- Marcadores: URLs desde `<URL>` y eliminación de mayúsculas artificiales.
- Regex: falsos prefijos de palabrotas y reconocimiento del `<3` ya definido en el original.
- Tokenización: el tokenizador de palabras anterior de TF-IDF sustituye la separación por espacios en frecuencias y estadísticas basadas en tokens.
- Combinación de las tres correcciones.

Los cambios no se aplican al baseline original. No se selecciona una corrección con el score externo para recalibrar después otro experimento.''', '''
        for MODELO in ['estilo_all85_catboost', 'estilo_markers85_catboost', 'estilo_regex85_catboost', 'estilo_tokenization85_catboost', 'estilo_combined85_catboost']:
            resultado = run_single(ctx, MODELO)
            show_results(resultado['tables'])
        ''')))
    output.append(('05_complementariedad_tfidf.ipynb',build(5,'Qué grupos complementan TF-IDF',
        '''Se comparan fusiones fijadas para 85, 19, 66, 76 sin MBTI, 57 sin MBTI y 85 corregidas. El control fijo de 85 evita mezclar el cambio de grupo con la selección de familia del ensemble original. Cada entrenamiento meta ajusta internamente los parámetros del grupo; las etiquetas reservadas no eligen modelos ni pesos. También se reproducen las tres concatenaciones Ridge con escalas internas.''', '''
        for MODELO in ['tfidf_estilo_writing19_ridge', 'tfidf_estilo_lexical66_ridge', 'tfidf_estilo_all85_ridge']:
            resultado = run_single(ctx, MODELO)
            show_results(resultado['tables'])
        for MODELO in [FIXED85, 'late_fusion_tfidf_writing19', 'late_fusion_tfidf_lexical66', 'late_fusion_tfidf_no_mbti76', 'late_fusion_tfidf_no_mbti57', 'late_fusion_tfidf_corrected85']:
            resultado = run_fusion(ctx, MODELO)
            show_results(resultado['tables'])
            display(pd.read_csv(ROOT / 'data/baselines_v3' / MODELO / 'pesos_finales.csv').round(3))
        ''')))
    output.append(('06_estabilidad_pareada.ipynb',build(6,'Diferencias pareadas por autor y fold',
        '''Se emparejan errores externos del mismo autor/rasgo, respetando las etiquetas ausentes y el cero válido. El delta de error cuadrático por autor es descriptivo; la métrica principal se recalcula concatenando predicciones, no promediando RMSE por autor/fold.

El bootstrap usa 5.000 remuestreos de autores, con todos sus rasgos juntos y estratificación por fold. Sus intervalos condicionan a las predicciones OOF ajustadas: no incluyen variabilidad de reentrenar/seleccionar modelos. Los cinco folds comparten datos de entrenamiento y no se tratan como cinco réplicas independientes. Se recalcula además el score excluyendo cada fold de la evaluación, sin reajustar modelos.''', '''
        from baselines.paired_oof import export
        estabilidad = export(ctx)
        display(estabilidad['folds'].round(3))
        display(estabilidad['bootstrap'].round(4))
        display(estabilidad['leave_fold_out'].round(3))
        display(estabilidad['authors'].head().round(3))
        display(estabilidad['summary'])
        ''')))
    output.append(('07_shap_validacion.ipynb',build(7,'SHAP de validación por rasgo y responsabilidad',
        '''Se usa Tree SHAP nativo de CatBoost sobre autores de validación con sus modelos externos. Ninguna etiqueta de validación se pasa al explicador. Se comprueba que SHAP + valor base + corrección de clipping reconstruye la predicción OOF. En autores vacíos las contribuciones son cero y el valor base es el prior.

Las familias semánticas se definieron antes de inspeccionar SHAP. Se muestran tanto la suma de magnitudes como la magnitud de la suma: las contribuciones de columnas correlacionadas pueden compensarse. SHAP no demuestra causalidad psicológica. Su asociación con residuos TF-IDF es descriptiva; los tests de complementariedad son las fusiones por grupos predefinidos. Las figuras/top de SHAP no se usan para seleccionar columnas o modelos.''', '''
        from baselines.estilo_v3_analysis import shap_tables
        SALIDA = ROOT / 'data/baselines_v3/estilo_ablation'
        SALIDA.mkdir(exist_ok=True)
        caracteristicas, familias, asociaciones = shap_tables(ctx, SALIDA)
        for rasgo in RASGOS:
            print(rasgo)
            display(caracteristicas.query("modelo == 'estilo_all85_catboost' and rasgo == @rasgo").nlargest(12, 'mean_abs_SHAP').round(3))
        display(familias.query("modelo == 'estilo_all85_catboost' and rasgo == 'conscientiousness'").sort_values('mean_abs_sum_SHAP', ascending=False).round(3))
        ''')))
    output.append(('08_resumen_estudio.ipynb',build(8,'Resultados completos, estabilidad e interpretación',
        'Se consolidan todas las métricas, comparaciones v2/v3, correlaciones, pesos, figuras y auditorías. Los resultados son OOF de autores; el test no aporta etiquetas. Las diferencias entre variantes no implican significación ni justifican elegir a posteriori otra variante como evaluación independiente.', '''
        from baselines.estilo_v3_analysis import export
        from IPython.display import Image
        informe = export(ROOT)
        display(informe['summary'].round(3))
        display(informe['traits'].round(3))
        display(informe['comparisons'].round(3))
        for imagen in ['ablacion_y_complementariedad', 'estabilidad_pareada', 'shap_cinco_rasgos', 'shap_responsabilidad_dependencias']:
            display(Image(filename=str(informe['output_dir'] / f'{imagen}.png')))
        print('Resultados y ZIP:', informe['output_dir'])
        ''')))
    return output


def main():
    folder=ROOT/'notebooks/v3'; folder.mkdir(exist_ok=True)
    notebooks=cases()
    if any((folder/name).exists() for name,_ in notebooks): raise FileExistsError('Refusing to overwrite v3 notebooks')
    for name,cells in notebooks:
        for cell in cells:
            if cell.cell_type=='code': compile(cell.source,name,'exec')
        nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'TECLIN - BIG FIVE (P5)','language':'python','name':'python3'},
            'language_info':{'name':'python','version':'3.12'},'corpus_version':3})
        nbformat.validate(nb); nbformat.write(nb,folder/name); print(folder/name)


if __name__=='__main__': main()
