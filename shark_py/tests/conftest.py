"""Ensure shark_py Numba cache locator is registered before test modules import numba."""
from __future__ import annotations

import shark_py  # noqa: F401
