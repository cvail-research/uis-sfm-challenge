#!/usr/bin/env python3
"""Evaluate a student 3D reconstruction against the COLMAP reference."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import cKDTree


PLY_TYPES = {
    "char": ("b", np.int8),
    "int8": ("b", np.int8),
    "uchar": ("B", np.uint8),
    "uint8": ("B", np.uint8),
    "short": ("h", np.int16),
    "int16": ("h", np.int16),
    "ushort": ("H", np.uint16),
    "uint16": ("H", np.uint16),
    "int": ("i", np.int32),
    "int32": ("i", np.int32),
    "uint": ("I", np.uint32),
    "uint32": ("I", np.uint32),
    "float": ("f", np.float32),
    "float32": ("f", np.float32),
    "double": ("d", np.float64),
    "float64": ("d", np.float64),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a submitted point cloud with the oxido2 COLMAP reference."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("data/oxido2/gt_colmap/pointcloud_sparse.ply"),
        help="Path to the reference PLY point cloud.",
    )
    parser.add_argument(
        "--submission",
        type=Path,
        required=True,
        help="Path to the student PLY point cloud.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluation"),
        help="Directory where metrics and preview files will be written.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=50_000,
        help="Maximum points sampled per cloud for evaluation and preview.",
    )
    parser.add_argument(
        "--icp-iterations",
        type=int,
        default=25,
        help="Number of rigid ICP iterations after center/scale normalization.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed used for point sampling.",
    )
    return parser.parse_args()


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    with path.open("rb") as file:
        header_lines = []
        while True:
            line = file.readline()
            if not line:
                raise ValueError(f"{path} is not a valid PLY file: missing end_header")
            text = line.decode("ascii").strip()
            header_lines.append(text)
            if text == "end_header":
                break

        fmt = None
        vertex_count = None
        vertex_props = []
        current_element = None

        for line in header_lines:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                current_element = parts[1]
                if parts[1] == "vertex":
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and current_element == "vertex":
                if parts[1] == "list":
                    raise ValueError("List properties inside vertex elements are not supported.")
                vertex_props.append((parts[1], parts[2]))

        if fmt not in {"ascii", "binary_little_endian"}:
            raise ValueError(f"Unsupported PLY format in {path}: {fmt}")
        if vertex_count is None:
            raise ValueError(f"{path} does not define a vertex element.")

        names = [name for _, name in vertex_props]
        for coord in ("x", "y", "z"):
            if coord not in names:
                raise ValueError(f"{path} is missing vertex property {coord!r}.")

        xyz_idx = [names.index("x"), names.index("y"), names.index("z")]
        color_names = ["red", "green", "blue"]
        has_color = all(name in names for name in color_names)
        color_idx = [names.index(name) for name in color_names] if has_color else []

        if fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                rows.append(file.readline().decode("ascii").split())
            raw = np.asarray(rows, dtype=float)
        else:
            struct_fmt = "<" + "".join(PLY_TYPES[prop_type][0] for prop_type, _ in vertex_props)
            stride = struct.calcsize(struct_fmt)
            rows = []
            for _ in range(vertex_count):
                rows.append(struct.unpack(struct_fmt, file.read(stride)))
            raw = np.asarray(rows)

    points = raw[:, xyz_idx].astype(np.float64)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]

    colors = None
    if has_color:
        colors = np.clip(raw[:, color_idx][finite], 0, 255).astype(np.uint8)

    if len(points) == 0:
        raise ValueError(f"{path} does not contain finite 3D points.")
    return points, colors


def sample_points(
    points: np.ndarray,
    colors: np.ndarray | None,
    max_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    if len(points) <= max_points:
        return points, colors
    idx = rng.choice(len(points), size=max_points, replace=False)
    sampled_colors = colors[idx] if colors is not None else None
    return points[idx], sampled_colors


def normalize(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    center = points.mean(axis=0)
    centered = points - center
    scale = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    if scale <= 0:
        raise ValueError("Point cloud scale is zero.")
    return centered / scale, center, scale


def kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    covariance = source_zero.T @ target_zero
    u_mat, _, vt_mat = np.linalg.svd(covariance)
    rotation = vt_mat.T @ u_mat.T
    if np.linalg.det(rotation) < 0:
        vt_mat[-1, :] *= -1
        rotation = vt_mat.T @ u_mat.T
    translation = target_center - source_center @ rotation.T
    return rotation, translation


def align_icp(
    reference: np.ndarray,
    submission: np.ndarray,
    iterations: int,
    max_pairs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    aligned = submission.copy()
    tree = cKDTree(reference)

    for _ in range(iterations):
        if len(aligned) > max_pairs:
            idx = rng.choice(len(aligned), size=max_pairs, replace=False)
            source = aligned[idx]
        else:
            source = aligned
        _, nearest = tree.query(source, k=1)
        target = reference[nearest]
        rotation, translation = kabsch(source, target)
        aligned = aligned @ rotation.T + translation
    return aligned


def compute_metrics(reference: np.ndarray, submission: np.ndarray) -> dict:
    ref_tree = cKDTree(reference)
    sub_tree = cKDTree(submission)
    sub_to_ref, _ = ref_tree.query(submission, k=1)
    ref_to_sub, _ = sub_tree.query(reference, k=1)

    thresholds = [0.01, 0.02, 0.05]
    fscores = {}
    for threshold in thresholds:
        precision = float(np.mean(sub_to_ref < threshold))
        recall = float(np.mean(ref_to_sub < threshold))
        denom = precision + recall
        fscore = 0.0 if denom == 0 else 2 * precision * recall / denom
        fscores[f"fscore_{threshold:g}"] = {
            "threshold_normalized_units": threshold,
            "precision": precision,
            "recall": recall,
            "fscore": float(fscore),
        }

    return {
        "reference_points": int(len(reference)),
        "submission_points": int(len(submission)),
        "mean_reference_to_submission": float(np.mean(ref_to_sub)),
        "mean_submission_to_reference": float(np.mean(sub_to_ref)),
        "chamfer_mean": float((np.mean(ref_to_sub) + np.mean(sub_to_ref)) / 2.0),
        "median_reference_to_submission": float(np.median(ref_to_sub)),
        "median_submission_to_reference": float(np.median(sub_to_ref)),
        "hausdorff_95": float(max(np.percentile(ref_to_sub, 95), np.percentile(sub_to_ref, 95))),
        **fscores,
    }


def color_to_plotly(colors: np.ndarray | None, fallback: str, count: int) -> list[str] | str:
    if colors is None:
        return fallback
    return [f"rgb({r},{g},{b})" for r, g, b in colors[:count]]


def write_preview(
    reference: np.ndarray,
    reference_colors: np.ndarray | None,
    submission: np.ndarray,
    submission_colors: np.ndarray | None,
    output_path: Path,
) -> None:
    fig = build_preview_figure(reference, reference_colors, submission, submission_colors)
    fig.write_html(output_path, include_plotlyjs="cdn")


def build_preview_figure(
    reference: np.ndarray,
    reference_colors: np.ndarray | None,
    submission: np.ndarray,
    submission_colors: np.ndarray | None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=reference[:, 0],
            y=reference[:, 1],
            z=reference[:, 2],
            mode="markers",
            name="Referencia COLMAP",
            marker={
                "size": 2,
                "color": color_to_plotly(reference_colors, "rgb(31, 119, 180)", len(reference)),
                "opacity": 0.75,
            },
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=submission[:, 0],
            y=submission[:, 1],
            z=submission[:, 2],
            mode="markers",
            name="Entrega alineada",
            marker={
                "size": 2,
                "color": color_to_plotly(submission_colors, "rgb(214, 39, 40)", len(submission)),
                "opacity": 0.55,
            },
        )
    )
    fig.update_layout(
        title="Comparacion de reconstrucciones 3D",
        scene={"aspectmode": "data"},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"orientation": "h"},
    )
    return fig


def evaluate_files(
    reference_path: Path,
    submission_path: Path,
    output_dir: Path,
    max_points: int = 50_000,
    icp_iterations: int = 25,
    seed: int = 7,
) -> tuple[dict, Path, Path, go.Figure]:
    rng = np.random.default_rng(seed)

    reference_points, reference_colors = read_ply(reference_path)
    submission_points, submission_colors = read_ply(submission_path)

    reference_points, reference_colors = sample_points(
        reference_points, reference_colors, max_points, rng
    )
    submission_points, submission_colors = sample_points(
        submission_points, submission_colors, max_points, rng
    )

    reference_norm, _, _ = normalize(reference_points)
    submission_norm, _, _ = normalize(submission_points)
    submission_aligned = align_icp(
        reference_norm,
        submission_norm,
        icp_iterations,
        max_pairs=min(max_points, 20_000),
        rng=rng,
    )

    metrics = compute_metrics(reference_norm, submission_aligned)
    metrics["alignment"] = {
        "method": "center_scale_normalization_plus_rigid_icp",
        "icp_iterations": icp_iterations,
        "distance_units": "normalized_reference_scale",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    preview_path = output_dir / "comparison.html"

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    preview_figure = build_preview_figure(
        reference_norm,
        reference_colors,
        submission_aligned,
        submission_colors,
    )
    preview_figure.write_html(preview_path, include_plotlyjs="cdn")
    return metrics, metrics_path, preview_path, preview_figure


def main() -> None:
    args = parse_args()
    metrics, metrics_path, preview_path, _ = evaluate_files(
        reference_path=args.reference,
        submission_path=args.submission,
        output_dir=args.output_dir,
        max_points=args.max_points,
        icp_iterations=args.icp_iterations,
        seed=args.seed,
    )

    print(f"Reference points: {metrics['reference_points']}")
    print(f"Submission points: {metrics['submission_points']}")
    print(f"Chamfer mean: {metrics['chamfer_mean']:.6f}")
    print(f"Mean ref->sub: {metrics['mean_reference_to_submission']:.6f}")
    print(f"Mean sub->ref: {metrics['mean_submission_to_reference']:.6f}")
    print(f"Metrics: {metrics_path}")
    print(f"Preview: {preview_path}")


if __name__ == "__main__":
    main()
