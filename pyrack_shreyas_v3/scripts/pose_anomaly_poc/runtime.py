from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RuntimeInfo:
    python: str
    executable: str
    platform: str
    torch: str | None
    torch_cuda_build: str | None
    cuda_available: bool
    cuda_device_name: str | None
    package_versions: dict[str, str | None]

    def to_dict(self) -> dict:
        return asdict(self)


def collect_runtime_info() -> RuntimeInfo:
    import platform
    import sys

    package_names = [
        "numpy",
        "cv2",
        "torch",
        "torchvision",
        "mmcv",
        "mmengine",
        "mmdet",
        "mmpose",
    ]
    versions: dict[str, str | None] = {}

    for name in package_names:
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", "installed")
        except Exception:
            versions[name] = None

    try:
        import torch

        torch_version = torch.__version__
        torch_cuda_build = torch.version.cuda
        cuda_available = torch.cuda.is_available()
        cuda_device_name = torch.cuda.get_device_name(0) if cuda_available else None
    except Exception:
        torch_version = None
        torch_cuda_build = None
        cuda_available = False
        cuda_device_name = None

    return RuntimeInfo(
        python=sys.version.replace("\n", " "),
        executable=sys.executable,
        platform=platform.platform(),
        torch=torch_version,
        torch_cuda_build=torch_cuda_build,
        cuda_available=cuda_available,
        cuda_device_name=cuda_device_name,
        package_versions=versions,
    )


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device

    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"

