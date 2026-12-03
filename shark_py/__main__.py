"""Module entrypoint for ``python -m shark_py``."""
from __future__ import annotations

import os

# Pin BLAS/OpenMP/Torch thread pools to 1 before NumPy/SciPy load.
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_key] = "1"

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
