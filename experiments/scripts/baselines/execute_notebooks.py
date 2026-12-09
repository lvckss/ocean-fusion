#!/usr/bin/env python3
"""Execute baseline notebooks in the project's uv environment and save outputs."""

import argparse
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


ROOT = Path(__file__).resolve().parents[1]


def execute(path):
    runtime = ROOT / '.jupyter/runtime'
    for key, relative in (
            ('JUPYTER_RUNTIME_DIR', 'runtime'), ('JUPYTER_DATA_DIR', 'data'),
            ('JUPYTER_CONFIG_DIR', 'config'), ('IPYTHONDIR', 'ipython')):
        directory = ROOT / '.jupyter' / relative
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    path = Path(path).resolve()
    notebook = nbformat.read(path, as_version=4)
    km = KernelManager(kernel_name='python3', connection_file=str(runtime / f'{path.stem}.json'))
    km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']

    def show_output(msg, cell, cell_index):
        if msg['msg_type'] == 'stream':
            print(msg['content']['text'], end='', flush=True)

    def checkpoint(cell, cell_index, execute_reply=None):
        nbformat.write(notebook, path)
        print(f'[{path.name}] celda {cell_index} ejecutada', flush=True)

    client = NotebookClient(notebook, km=km, timeout=None,
                            resources={'metadata': {'path': str(ROOT)}},
                            on_cell_executed=checkpoint)
    # nbclient exposes output messages via process_message; forwarding streams
    # keeps long CV runs observable while all outputs stay in the notebook.
    original = client.process_message

    def process_message(msg, cell, cell_index):
        show_output(msg, cell, cell_index)
        return original(msg, cell, cell_index)

    client.process_message = process_message
    print(f'Ejecutando {path.name} con {sys.executable}', flush=True)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)
        if km.has_kernel:
            km.shutdown_kernel(now=True)
    print(f'Guardado con resultados: {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebooks', nargs='*', type=Path)
    args = parser.parse_args()
    paths = args.notebooks or [ROOT / 'notebooks/01_baseline_media.ipynb',
                               ROOT / 'notebooks/02_baseline_tfidf_ridge.ipynb',
                               ROOT / 'notebooks/03_baseline_tfidf_chars_ridge.ipynb',
                               ROOT / 'notebooks/04_baseline_tfidf_words_chars_ridge.ipynb',
                               ROOT / 'notebooks/05_roberta_words_ridge.ipynb',
                               ROOT / 'notebooks/06_roberta_chars_ridge.ipynb',
                               ROOT / 'notebooks/07_roberta_words_chars_ridge.ipynb']
    for path in paths:
        execute(path)


if __name__ == '__main__':
    main()
