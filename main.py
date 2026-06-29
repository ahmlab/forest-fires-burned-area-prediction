"""
Entry point for the Forest Fires burned-area prediction project.

Usage
-----
    python main.py
    python main.py --data path/to/fires.csv

Run from the project root (the directory containing this file and
`src/`).
"""

import argparse

from src.pipeline import print_summary, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/fires.csv",
        help="Path to the fires.csv dataset (default: data/fires.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comparison = run_pipeline(data_path=args.data)
    print_summary(comparison)


if __name__ == "__main__":
    main()
