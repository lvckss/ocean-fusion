#!/usr/bin/env python3
"""Create isolated v2 experiments from the existing shared notebook templates."""

from pathlib import Path

import nbformat

from baselines.create_notebooks import mean_cells, md
from baselines.create_lexical_notebooks import lexical_cells
from baselines.create_roberta_notebooks import neural_cells


ROOT = Path(__file__).resolve().parents[1]


def experiment_cells(number):
    if number == 1:
        cells = mean_cells()
    elif number == 2:
        # The same single-view Ridge, using the shared kernel cache also used
        # by the character and fusion notebooks. Vocabulary/IDF still refit
        # inside every inner and outer partition.
        cells = lexical_cells(False)
        cells[0] = md('# 02 · TF-IDF de palabras + Ridge\n\nTECLIN - BIG FIVE (P5).')
        cells[5].source = cells[5].source.replace('tfidf_chars_ridge', 'tfidf_words_ridge')
        cells[5].source = cells[5].source.replace("['chars']", "['words']")
        cells[5].source = cells[5].source.replace("{'chars': 1.0}", "{'words': 1.0}")
        cells[18].source = cells[18].source.replace(
            "['media', 'tfidf_words_ridge', 'tfidf_chars_ridge']",
            "['media', 'tfidf_words_ridge']")
        cells[18].source = cells[18].source.replace(
            'comparacion_individuales.csv', 'comparacion_baselines.csv')
    elif number in (3, 4):
        cells = lexical_cells(number == 4)
    elif number in (5, 6, 7):
        views = {5: ['words'], 6: ['chars'], 7: ['words', 'chars']}[number]
        cells = neural_cells(views, number)
    else:
        raise ValueError('Choose a notebook number between 1 and 7')

    cells[0].source += (
        '\n\n**Corpus v2:** se permiten menciones de inventarios y tests de personalidad. '
        'Se mantienen los demás filtros, autores, folds y parámetros de v1. '
        'Resultados independientes en `data/baselines_v2/`.')
    for cell in cells:
        if cell.cell_type != 'code':
            continue
        source = cell.source.replace('data/features', 'data/features_v2')
        source = source.replace('data/baselines', 'data/baselines_v2')
        source = source.replace('load_dataset(ROOT)', """load_dataset(
    ROOT, posts_path=ROOT / 'data/processed_v2/posts_clean.csv',
    stats_path=ROOT / 'data/processed_v2/authors_summary.csv',
    features_dir=ROOT / 'data/features_v2/tfidf_full')""")
        source = source.replace(
            'compare_results(ROOT)',
            "compare_results(ROOT, results_dir=ROOT / 'data/baselines_v2')")
        for names in ('MODELOS_COMPARACION', 'disponibles'):
            source = source.replace(
                f'compare_models(ROOT, {names})',
                f"compare_models(ROOT, {names}, results_dir=ROOT / 'data/baselines_v2')")
        source = source.replace(
            "extract_embeddings(device='cuda', batch_size=64)",
            """extract_embeddings(
        device='cuda', batch_size=64, offline=True,
        posts_path=ROOT / 'data/processed_v2/posts_clean.csv',
        blocks_dir=ROOT / 'data/features_v2/roberta_blocks_64x512',
        output_dir=FEATURES_ROBERTA)""")
        compile(source, f'corpus_v2_notebook_{number}', 'exec')
        cell.source = source
    return cells


def main():
    destination = ROOT / 'notebooks/v2'
    destination.mkdir(parents=True, exist_ok=True)
    filenames = [
        '01_baseline_media.ipynb', '02_baseline_tfidf_ridge.ipynb',
        '03_baseline_tfidf_chars_ridge.ipynb',
        '04_baseline_tfidf_words_chars_ridge.ipynb',
        '05_roberta_words_ridge.ipynb', '06_roberta_chars_ridge.ipynb',
        '07_roberta_words_chars_ridge.ipynb',
    ]
    paths = [destination / filename for filename in filenames]
    if any(path.exists() for path in paths):
        raise FileExistsError('Refusing to overwrite existing v2 notebooks')
    for number, path in enumerate(paths, 1):
        notebook = nbformat.v4.new_notebook(cells=experiment_cells(number), metadata={
            'kernelspec': {'display_name': 'TECLIN - BIG FIVE (P5)',
                           'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
            'corpus_version': 2,
        })
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        print(path)


if __name__ == '__main__':
    main()
