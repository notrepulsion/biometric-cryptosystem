#!/usr/bin/env python3
"""Utility to prefetch FaceNet/MTCNN weights for offline use.

Run this script once while you have internet access to cache the pretrained
weights under a project-local directory (default: ``../models``). Subsequent
executions of the biometric system can then reuse the cached assets without
contacting external hosts.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List


def configure_torch_home(target_dir: Path) -> Path:
    """Ensure TORCH_HOME points at ``target_dir`` and the directory exists."""
    target_dir = target_dir.expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(target_dir)
    return target_dir


def warm_start_models(device: str = "cpu") -> List[Path]:
    """Instantiate facenet_pytorch models so their weights are cached locally."""

    # Lazy imports keep the startup fast when the script is used for --list/--dry-run.
    import torch  # type: ignore
    from facenet_pytorch import MTCNN, InceptionResnetV1  # type: ignore

    device_obj = torch.device(device)

    # MTCNN downloads three detector weights (P-Net, R-Net, O-Net).
    mtcnn = MTCNN(
        image_size=160,
        margin=20,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=True,
        device=device_obj,
        keep_all=False,
    )

    # InceptionResnetV1 downloads the vggface2 checkpoint when ``pretrained`` is set.
    _ = InceptionResnetV1(pretrained="vggface2").eval().to(device_obj)

    # Collect all resolved checkpoint files that were materialised during instantiation.
    torch_home = Path(os.environ["TORCH_HOME"]).expanduser().resolve()
    checkpoint_root = torch_home / "checkpoints"
    return sorted(checkpoint_root.glob("*.pth"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=Path(__file__).resolve().parent.parent / "models",
        type=Path,
        help="Directory where the downloaded model weights should be stored.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device used when instantiating models (defaults to cpu).",
    )
    args = parser.parse_args()

    target_dir = configure_torch_home(args.output_dir)
    weight_files = warm_start_models(device=args.device)

    if not weight_files:
        print("No weight files were discovered. Ensure facenet-pytorch is installed.")
        return

    print(f"Cached {len(weight_files)} checkpoint(s) under {target_dir / 'checkpoints'}:")
    for weight_file in weight_files:
        print(f"  - {weight_file}")


if __name__ == "__main__":
    main()
