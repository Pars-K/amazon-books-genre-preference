from pathlib import Path
import os, sys
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'src'))
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
