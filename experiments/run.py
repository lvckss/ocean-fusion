"""Run archived modules without changing their code or cached signatures.

Usage: uv run python -m experiments.run -m baselines.verify_estilo_v3 --help
"""

import os
from pathlib import Path
import runpy
import sys

from experiments._compat import install


def main():
    if len(sys.argv) < 3 or sys.argv[1] != '-m':
        raise SystemExit('Uso: python -m experiments.run -m MODULO [argumentos]')
    root = Path(__file__).resolve().parents[1]
    paths = [str(root / 'experiments/_bootstrap'), str(root)]
    if os.environ.get('PYTHONPATH'):
        paths.append(os.environ['PYTHONPATH'])
    os.environ['PYTHONPATH'] = os.pathsep.join(paths)
    install()
    module, arguments = sys.argv[2], sys.argv[3:]
    sys.argv = [module, *arguments]
    runpy.run_module(module, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
