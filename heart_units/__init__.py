"""Unit-inconsistency study on the UCI Heart Disease processed cohorts."""

from __future__ import annotations

import os

# Keep numeric libraries from grabbing every core once scenario workers start.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "1.0.0"
