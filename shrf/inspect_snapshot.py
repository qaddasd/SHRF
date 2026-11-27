"""Inspect a portable stream snapshot without instantiating its decoder."""
import argparse
import json
from pathlib import Path
from pickle import UnpicklingError

import torch

from ._snapshot import inspect_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        checkpoint = torch.load(args.path, map_location="cpu", weights_only=True)
        report = inspect_snapshot(checkpoint)
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
