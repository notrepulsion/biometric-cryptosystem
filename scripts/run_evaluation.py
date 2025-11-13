#!/usr/bin/env python3
"""Run the biometric system evaluation and persist metrics to ``results/``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biometric_cryptosystem import BiometricCryptosystem
from evaluator import SystemEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=Path(__file__).resolve().parent.parent / "data",
        type=Path,
        help="Path to the dataset root containing per-identity subdirectories.",
    )
    parser.add_argument(
        "--identities",
        default=3,
        type=int,
        help="Number of identities to include in the evaluation run.",
    )
    parser.add_argument(
        "--output",
        default=Path(__file__).resolve().parent.parent / "results" / "metrics.json",
        type=Path,
        help="Destination JSON file for persisted metrics.",
    )
    parser.add_argument(
        "--binary-length",
        default=40,
        type=int,
        help="Number of binary pairs used by the cryptosystem (standard: 40).",
    )
    parser.add_argument(
        "--error-tolerance",
        default=0.25,
        type=float,
        help="Fraction of byte errors tolerated during vault recovery (standard: 0.20-0.25).",
    )
    args = parser.parse_args()

    cryptosystem = BiometricCryptosystem(
        binary_length=args.binary_length,
        error_tolerance=args.error_tolerance,
        seed=42,
    )
    evaluator = SystemEvaluator(cryptosystem)

    evaluator.evaluate_on_dataset(
        str(args.dataset),
        num_identities=args.identities,
        save_metrics_path=str(args.output),
    )


if __name__ == "__main__":
    main()
