from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import check_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the COCO-style pose dataset layout.")
    parser.add_argument(
        "--dataset",
        default=str(Path.cwd() / "pose_dataset"),
        help="Dataset root containing train, val, and annotations folders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = check_dataset(args.dataset)
    print(json.dumps(result.to_dict(), indent=2))
    if not result.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

