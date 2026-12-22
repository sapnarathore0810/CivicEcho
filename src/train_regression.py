"""Command-line entry point for Stage 2 regression experiments."""
from __future__ import annotations

import argparse

from src.regression import audit_stage1_partitions, finalize_comparison, run_family

FAMILIES = ["baseline", "simple", "linear", "gradient", "polynomial", "regularized", "knn", "tree", "svr", "target_transform"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--finalize", action="store_true", help="Write the consolidated comparison after requested families run")
    args = parser.parse_args()
    print("Stage 1 audit", audit_stage1_partitions())
    for family in args.families:
        print(f"\nRunning family {family}")
        print(run_family(family).to_string(index=False))
    if args.finalize:
        print("\nValidation comparison summary", finalize_comparison())


if __name__ == "__main__":
    main()
