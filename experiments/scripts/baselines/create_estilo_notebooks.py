"""Reproducible notebooks for lexical/writing group ablation and strict fusion."""

import nbformat

from baselines.create_notebooks import ROOT, IMPORTS, PROTOCOL, md, code

CASES = [
    (21, 'estilo_writing19_ridge', '19 estadísticas de escritura + Ridge'),
    (22, 'estilo_lexical66_ridge', '66 características léxicas + Ridge'),
    (23, 'estilo_all85_ridge', '85 características originales + Ridge'),
    (24, 'estilo_all85_catboost', '85 características originales + CatBoost'),
    (25, 'estilo_all85_svr_rbf', '85 características originales + SVR-RBF'),
    (26, 'tfidf_estilo_writing19_ridge', 'TF-IDF + 19 estadísticas de escritura + Ridge'),
    (27, 'tfidf_estilo_lexical66_ridge', 'TF-IDF + 66 características léxicas + Ridge'),
    (28, 'tfidf_estilo_all85_ridge', 'TF-IDF + 85 características originales + Ridge'),
]

DESIGN = '''
    ## Extractor y separación de información

    `features/estilo.py` se mantiene idéntico al archivo del compañero, comprobado
    con SHA-256. Se aplica al corpus limpio v2 en el mismo orden de posts, con el
    separador literal espacio/salto de línea/espacio. `n_posts_orig` significa
    número de posts limpios antes del truncado interno del extractor. Se conservan
    todos los autores y las 36 etiquetas ausentes; cero sigue siendo válido.

    El original limita el texto a 5 millones de caracteres y calcula TTR sobre
    20.000 elementos separados por espacios. No es una tokenización lingüística:
    las frecuencias pueden superar uno, algunas categorías se solapan y hay
    coincidencias discutibles. El módulo interpreta un documento vacío como
    un post corto; el adaptador externo asigna un vector cero y la predicción
    recibe el prior del entrenamiento, de acuerdo con el protocolo común.

    El preprocesado conserva case, puntuación, espacios y entidades HTML, pero
    sustituye URLs y menciones por `<URL>` y `<USER>`. El contador original `http`
    deja de contar esos enlaces, aunque puede contar cadenas residuales, e
    introduce mayúsculas artificiales en otras columnas. No se corrige en silencio:
    el notebook 29 contiene un control separado que adapta solo esos contadores.
    Las referencias a tests se auditan sin usar las etiquetas ni reconstruir scores.
    Las menciones a MBTI/eneagrama están permitidas en v2: son señal de autoinforme
    relacionada, no necesariamente revelaciones directas de la etiqueta Big Five.

    ## Validación y escala

    Se conservan cinco folds externos, tres internos y las semillas anteriores.
    Cada rasgo usa únicamente sus etiquetas observadas. StandardScaler se ajusta
    dentro de cada entrenamiento para Ridge y SVR; CatBoost usa valores originales.
    No se escala con validación ni test y no se hace early stopping externo.

    Ridge conserva el grid de alpha anterior. SVR fija epsilon=1 y busca
    C en 1/10/100/1000 y gamma en 0,1/1/10 dividido por dimensiones no constantes.
    CatBoost fija 300 árboles, learning rate 0,05, CPU y semillas, y busca profundidad
    2/4 y L2 3/30. Se usan cinco predictores con máscaras independientes.

    En las concatenaciones, TF-IDF mantiene palabras/caracteres al 50 %. El bloque
    denso estandarizado se divide por la raíz del número de columnas no constantes
    del entrenamiento para controlar su energía media. Se concatenan
    `sqrt(1-lambda) * TFIDF` y `sqrt(lambda) * estilo_escalado`. Lambda se busca en
    0/0,01/0,1/0,5/0,9 conjuntamente con alpha, por rasgo y dentro de los folds.
    Lambda=0 incluye el TF-IDF original. No se normaliza de nuevo el conjunto.
'''


def cells_for(number, name, title):
    return [md(f'# {number:02d} · {title}\n\nTECLIN - BIG FIVE (P5), corpus v2.'),
            md(PROTOCOL), md(DESIGN), code(IMPORTS), code(f'''
                from baselines.estilo_experiment import context, run_single
                ctx = context(ROOT)
                datos = ctx['data']
                y_train = datos['y_train']
                mask_train = datos['mask_train']
                folds_train = datos['folds_train']
                MODELO = {name!r}
                resultado = run_single(ctx, MODELO)
                show_results(resultado['tables'])
            '''), code('''
                SALIDA = ROOT / 'data/baselines_v2' / MODELO
                display(pd.read_csv(SALIDA / 'seleccion_por_fold.csv').round(3))
                display(pd.read_csv(SALIDA / 'seleccion_final.csv').round(3))
                print('Modelos, predicciones, tablas y auditoría de selección:', SALIDA)
            ''')]


def controls():
    return [md('# 29 · Controles de volumen, MBTI y preprocesado'), md(PROTOCOL), md(DESIGN), code(IMPORTS),
            md('''
                17 estadísticas excluyen los dos logaritmos de volumen; el control
                de 2 variables utiliza solo esos logaritmos. El control de 57 léxicas
                elimina las nueve columnas explícitas de MBTI, conservando el texto
                y el resto de columnas; no elimina toda posible señal relacionada.

                El control de marcadores conserva 85 columnas y cambia solo `url`,
                `caps` y `allcaps`: recupera URLs desde `<URL>` y resta las mayúsculas
                generadas por `<URL>/<USER>`. Mantiene las demás definiciones y no
                reconstruye la longitud original de los enlaces. El baseline 23
                permanece intacto y es la referencia de este control.
            '''), code('''
                from baselines.estilo_experiment import context, run_single
                ctx = context(ROOT)
                for MODELO in ['estilo_volume2_ridge', 'estilo_writing17_ridge', 'estilo_lexical57_no_mbti_ridge']:
                    resultado = run_single(ctx, MODELO)
                    show_results(resultado['tables'])
                from features.estilo_marker_control import experiment_context
                ctx_control = experiment_context(ROOT)
                resultado = run_single(ctx_control, 'estilo_all85_markers_control_ridge')
                show_results(resultado['tables'])
            ''')]


def fusion():
    return [md('# 30 · Selección interna de familia y late fusion por rasgo'), md(PROTOCOL), code(IMPORTS), md('''
                Se comparan las cinco familias aisladas de 21–25 mediante RMSE
                interno medio. Cada familia elige sus parámetros por rasgo en
                esos mismos tres folds. La familia ganadora se determina dentro
                de cada entrenamiento externo, no a partir del ranking externo.
                Se evalúa también ese procedimiento como predictor independiente.

                Para la fusión hay tres niveles: evaluación externa, OOF meta
                para ajustar pesos y CV de parámetros/familia dentro de cada
                entrenamiento meta. StandardScaler, familia e hiperparámetros
                nunca ven la etiqueta del autor predicho en meta OOF. El peso
                convexo por rasgo se aprende sin intercepto, con máscara de etiquetas.
                Para test se repite el procedimiento dentro de todo train.
            '''), code('''
                from baselines.estilo_experiment import context, run_selector, run_fusion
                ctx = context(ROOT)
                seleccionado = run_selector(ctx)
                show_results(seleccionado['tables'])
                resultado = run_fusion(ctx)
                show_results(resultado['tables'])
            '''), code('''
                SALIDA = ROOT / 'data/baselines_v2/late_fusion_tfidf_estilo'
                display(pd.read_csv(SALIDA / 'pesos_por_fold.csv').round(3))
                display(pd.read_csv(SALIDA / 'pesos_finales.csv').round(3))
                display(pd.read_csv(ROOT / 'data/baselines_v2/estilo_selected_nested/seleccion_familia_final.csv').round(3))
            ''')]


def diagnostics():
    return [md('# 31 · Aportación léxica, estilo, volumen y fusión'), code(IMPORTS), md('''
                Las correlaciones se calculan sobre predicciones externas OOF,
                respecto a TF-IDF de palabras + caracteres. Se muestran Pearson
                de predicciones y Pearson/Spearman de residuos y − predicción,
                con etiquetas observadas y separando autores con texto.
                No se usan estas correlaciones para ajustar la fusión.

                Las diferencias por grupo y por rasgo son descriptivas. Los pesos
                del modelo y las frecuencias no se interpretan como causas ni
                como medidas psicológicas validadas. El informe conserva los
                errores conocidos del baseline original y un control separado
                de compatibilidad con los marcadores del preprocesado.

                Límite de validez: la auditoría adicional de listas O/C/E/A/N y
                resultados OCEAN con porcentajes encuentra candidatos que el filtro
                actual no elimina. El baseline conserva v2; sus mejoras no se
                certifican libres de revelaciones de tests. Consulta
                `estilo_ablation/leakage_review.json` y la revisión local.
            '''), code('''
                from baselines.estilo_reporting import export
                from IPython.display import Image
                informe = export(ROOT)
                display(informe['summary'].round(3))
                display(informe['traits'].round(3))
                display(informe['contributions'].round(3))
                display(informe['correlations'].query("grupo == 'todos'").round(3))
                display(Image(filename=str(informe['plot'])))
                print('Tablas, figuras y ZIP:', informe['output_dir'])
            ''')]


def main():
    paths = [(ROOT / 'notebooks/v2' / f'{n:02d}_{name}.ipynb', cells_for(n, name, title)) for n, name, title in CASES]
    paths.extend([(ROOT / 'notebooks/v2/29_estilo_controls.ipynb', controls()),
                  (ROOT / 'notebooks/v2/30_estilo_selected_late_fusion.ipynb', fusion()),
                  (ROOT / 'notebooks/v2/31_estilo_ablation_diagnostics.ipynb', diagnostics())])
    if any(path.exists() for path, _ in paths):
        raise FileExistsError('Refusing to overwrite existing estilo notebooks')
    for path, cells in paths:
        for cell in cells:
            if cell.cell_type == 'code':
                compile(cell.source, str(path), 'exec')
        nb = nbformat.v4.new_notebook(cells=cells, metadata={
            'kernelspec': {'display_name': 'TECLIN - BIG FIVE (P5)', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'}, 'corpus_version': 2})
        nbformat.validate(nb); nbformat.write(nb, path); print(path)


if __name__ == '__main__':
    main()
