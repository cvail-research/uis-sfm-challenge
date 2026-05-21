#!/usr/bin/env python3
"""Generate a precomputed UniK3D baseline point cloud for the oxido2 scene.

This script is intentionally not part of the Space runtime. It is used offline to
create `data/oxido2/baselines/unik3d_vits_single_view.ply`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a UniK3D single-view baseline PLY.")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("data/oxido2/images/IMG_20240604_110420.jpg"),
        help="Input RGB image used for the monocular baseline.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/oxido2/baselines/unik3d_vits_single_view.ply"),
        help="Output baseline PLY.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/oxido2/baselines/unik3d_vits_single_view.json"),
        help="Output metadata JSON.",
    )
    parser.add_argument("--model", default="lpiccinelli/unik3d-vits")
    parser.add_argument("--max-long-edge", type=int, default=1200)
    parser.add_argument("--max-points", type=int, default=100_000)
    parser.add_argument("--resolution-level", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Inference device. CPU is the default because it produced stable finite outputs locally.",
    )
    return parser.parse_args()


def resize_image(image: Image.Image, max_long_edge: int) -> Image.Image:
    width, height = image.size
    long_edge = max(width, height)
    if long_edge <= max_long_edge:
        return image
    scale = max_long_edge / long_edge
    new_size = (round(width * scale), round(height * scale))
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    return image.resize(new_size, resample)


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write("ply\n")
        file.write("format ascii 1.0\n")
        file.write(f"element vertex {len(points)}\n")
        file.write("property float x\n")
        file.write("property float y\n")
        file.write("property float z\n")
        file.write("property uchar red\n")
        file.write("property uchar green\n")
        file.write("property uchar blue\n")
        file.write("end_header\n")
        for point, color in zip(points, colors):
            file.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    from unik3d.models import UniK3D

    device = torch.device(args.device)
    model = UniK3D.from_pretrained(args.model)
    model.resolution_level = args.resolution_level
    model.interpolation_mode = "bilinear"
    model = model.to(device).eval()

    image = Image.open(args.image).convert("RGB")
    original_size = image.size
    image = resize_image(image, args.max_long_edge)
    rgb_np = np.asarray(image)
    rgb_torch = torch.from_numpy(rgb_np).permute(2, 0, 1)

    outputs = model.infer(rgb_torch, normalize=True)

    points_tensor = outputs["points"]
    points = points_tensor.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy()
    colors = rgb_np.reshape(-1, 3)
    points = points.reshape(-1, 3)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    colors = colors[valid]

    if len(points) == 0:
        raise RuntimeError("UniK3D produced no finite 3D points.")

    if len(points) > args.max_points:
        idx = rng.choice(len(points), size=args.max_points, replace=False)
        points = points[idx]
        colors = colors[idx]

    write_ply(args.output, points, colors)

    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(
        json.dumps(
            {
                "baseline_id": "unik3d_vits_single_view",
                "model": args.model,
                "source_image": str(args.image),
                "original_image_size": {"width": original_size[0], "height": original_size[1]},
                "inference_image_size": {"width": image.size[0], "height": image.size[1]},
                "resolution_level": args.resolution_level,
                "points": int(len(points)),
                "note": "Single-view monocular baseline. It is not a multi-view SfM reconstruction.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {len(points)} points to {args.output}")
    print(f"Wrote metadata to {args.metadata}")


if __name__ == "__main__":
    main()
