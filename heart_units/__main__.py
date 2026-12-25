"""Run the full study from the command line: python -m heart_units"""

from __future__ import annotations

import argparse
from multiprocessing import freeze_support

from heart_units.pipeline import run_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the heart-disease unit-inconsistency study.")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    run_id = run_all(workers=args.workers)
    print(f"Run id: {run_id}")


if __name__ == "__main__":
    freeze_support()
    main()
