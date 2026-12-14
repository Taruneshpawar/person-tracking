from __future__ import annotations

import json

from .runtime import collect_runtime_info


def main() -> None:
    info = collect_runtime_info().to_dict()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

