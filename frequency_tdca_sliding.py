"""Four-target zero-padded TDCA using the existing frequency online framework.

This entry point can live in D:/experiment or in frequency_etrca_sliding.
Use the existing --config files; only their method is overridden to TDCA.
Defaults: delays=5 processed samples, harmonics=3, n_components=8.
"""
import multiprocessing as mp
from pathlib import Path
import sys

# Resolve the shared framework independently of the launch working directory.
_HERE = Path(__file__).resolve().parent
_FRAMEWORK = (_HERE/'frequency_etrca_sliding'
              if (_HERE/'frequency_etrca_sliding'/'online_core.py').is_file() else _HERE)
if not (_FRAMEWORK/'online_experiment.py').is_file():
    raise ImportError(f'Frequency online framework not found at {_FRAMEWORK}')
sys.path.insert(0, str(_FRAMEWORK))
from online_experiment import main as _run_experiment


def main(argv=None):
    return _run_experiment(argv, method='TDCA')


if __name__ == '__main__':
    mp.freeze_support()
    raise SystemExit(main())
