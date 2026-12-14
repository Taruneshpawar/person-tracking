"""Setup checks only. No training, camera access or package installation."""
import argparse
import importlib
import importlib.metadata as metadata
from pathlib import Path
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-model", action="store_true",
                        help="Initialize the existing RTMPose wrapper; may download its two public weights")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True
    print("Repository:", root)
    print("Python:", platform.python_version(), sys.executable)
    if sys.version_info[:2] != (3, 10):
        print("WARNING: the documented compiled-wheel profile is Python 3.10 x64.")
    errors = []
    try:
        from packaging.requirements import Requirement
        for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "--")):
                continue
            requirement = Requirement(line)
            if requirement.marker and not requirement.marker.evaluate():
                continue
            try:
                version = metadata.version(requirement.name)
                if version not in requirement.specifier:
                    errors.append(f"{requirement.name}: installed {version}, required {requirement.specifier}")
            except metadata.PackageNotFoundError:
                errors.append(f"Missing package: {requirement.name}")
    except ImportError as exc:
        errors.append(f"Cannot check requirement versions: {exc}")
    for name in ("cv2", "numpy", "torch", "torchvision", "mmengine", "mmcv", "mmdet",
                 "mmpose", "demo.phase456_demo"):
        try:
            module = importlib.import_module(name)
            print("Import OK:", name, getattr(module, "__version__", ""))
        except Exception as exc:
            errors.append(f"Import failed for {name}: {exc}")
    try:
        import torch
        from mmcv.ops import nms
        print("Torch CUDA build:", torch.version.cuda)
        print("CUDA available:", torch.cuda.is_available())
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
        else:
            print("WARNING: CPU selected; live inference will be slower.")
        boxes = torch.tensor([[0., 0., 10., 10.]], device=device)
        scores = torch.tensor([0.9], device=device)
        nms(boxes, scores, 0.5)
        print("Compiled MMCV NMS OK:", device)
        cache = Path(torch.hub.get_dir()) / "checkpoints"
        print("Model cache:", cache)
        for name in (
            "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth",
            "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth",
        ):
            p = cache / name
            print("Cached:" if p.is_file() else "Not cached yet:", p)
        if args.load_model and not errors:
            from pose_anomaly_poc.rtmpose_infer import RTMPoseEstimator
            estimator = RTMPoseEstimator()
            print("Model initialization OK:", estimator.device)
    except Exception as exc:
        errors.append(f"Compiled ops/model check failed: {exc}")
    if any(name == "anomaly" or name.startswith("anomaly.") for name in sys.modules):
        errors.append("Unexpected legacy anomaly import detected")
    for error in errors:
        print("ERROR:", error)
    print("Setup check:", "FAILED" if errors else "PASSED")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
