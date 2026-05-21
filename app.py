from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import gradio as gr
import plotly.graph_objects as go

from scripts.evaluate_reconstruction import evaluate_files


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "data/oxido2/gt_colmap/pointcloud_sparse.ply"
BASELINE_UNIK3D = ROOT / "data/oxido2/baselines/unik3d_vits_single_view.ply"
DISPLAY_ZERO_EPS = 1e-12


def _clean_number(value: float | int) -> float | int:
    if isinstance(value, int):
        return value
    if abs(value) < DISPLAY_ZERO_EPS:
        return 0.0
    return round(float(value), 6)


def _clean_metrics_for_display(value):
    if isinstance(value, dict):
        return {key: _clean_metrics_for_display(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_metrics_for_display(item) for item in value]
    if isinstance(value, float):
        return _clean_number(value)
    return value


def _metric_rows(metrics: dict) -> list[list[str | float | int]]:
    fscore = metrics["fscore_0.05"]
    rows: list[list[str | float | int]] = [
        ["Puntos referencia", metrics["reference_points"]],
        ["Puntos entrega", metrics["submission_points"]],
        ["Chamfer medio (error global) ↓", _clean_number(metrics["chamfer_mean"])],
        [
            "Media referencia -> entrega (faltantes) ↓",
            _clean_number(metrics["mean_reference_to_submission"]),
        ],
        [
            "Media entrega -> referencia (ruido extra) ↓",
            _clean_number(metrics["mean_submission_to_reference"]),
        ],
        [
            f"F-score {fscore['threshold_normalized_units']} (coincidencia) ↑",
            _clean_number(fscore["fscore"]),
        ],
    ]
    return rows


def _single_trace_figure(source_figure: go.Figure, trace_index: int, title: str) -> go.Figure:
    figure = go.Figure(data=[source_figure.data[trace_index]])
    figure.update_layout(
        title=title,
        scene={"aspectmode": "data"},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        showlegend=False,
    )
    return figure


def _evaluate_pointcloud(submission_path: Path, run_name: str):
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "evaluation"
        metrics, metrics_path, preview_path, preview_figure = evaluate_files(
            reference_path=REFERENCE,
            submission_path=submission_path,
            output_dir=output_dir,
        )

        display_metrics_json = json.dumps(_clean_metrics_for_display(metrics), indent=2)
        raw_metrics_json = json.dumps(metrics, indent=2)

        persistent_dir = ROOT / f"outputs/{run_name}"
        persistent_dir.mkdir(parents=True, exist_ok=True)
        persistent_metrics = persistent_dir / "metrics.json"
        persistent_preview = persistent_dir / "comparison.html"
        persistent_metrics.write_text(raw_metrics_json, encoding="utf-8")
        persistent_preview.write_text(preview_path.read_text(encoding="utf-8"), encoding="utf-8")

    return (
        _metric_rows(metrics),
        display_metrics_json,
        _single_trace_figure(preview_figure, 0, "Referencia COLMAP"),
        _single_trace_figure(preview_figure, 1, "Entrega alineada"),
        str(persistent_metrics),
    )


def evaluate_submission(submission_file: str | None):
    if submission_file is None:
        raise gr.Error("Sube una nube de puntos en formato .ply.")

    submission_path = Path(submission_file)
    if submission_path.suffix.lower() != ".ply":
        raise gr.Error("La entrega debe estar en formato .ply.")

    return _evaluate_pointcloud(submission_path, "gradio_last_run")


def evaluate_unik3d_baseline():
    if not BASELINE_UNIK3D.exists():
        raise gr.Error("No se encontro la baseline UniK3D precomputada.")
    return _evaluate_pointcloud(BASELINE_UNIK3D, "baseline_unik3d")


with gr.Blocks(title="UIS SfM Challenge") as demo:
    gr.Markdown(
        """
        # UIS SfM Challenge

        Sube una reconstruccion 3D en formato `.ply` para compararla con la referencia COLMAP de la escena `oxido2`.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            submission = gr.File(
                label="Entrega .ply",
                file_types=[".ply"],
                type="filepath",
            )
            run_button = gr.Button("Evaluar reconstruccion", variant="primary")
            baseline_button = gr.Button("Ver baseline UniK3D")
            metrics_table = gr.Dataframe(
                headers=["Metrica", "Valor"],
                datatype=["str", "str"],
                label="Resumen",
                interactive=False,
            )
            metrics_download = gr.File(label="Descargar metricas JSON")
        with gr.Column(scale=2):
            with gr.Row():
                reference_preview = gr.Plot(label="Referencia COLMAP")
                submission_preview = gr.Plot(label="Entrega alineada")
            metrics_json = gr.Code(label="Metricas completas", language="json")

    run_button.click(
        evaluate_submission,
        inputs=submission,
        outputs=[
            metrics_table,
            metrics_json,
            reference_preview,
            submission_preview,
            metrics_download,
        ],
    )
    baseline_button.click(
        evaluate_unik3d_baseline,
        inputs=None,
        outputs=[
            metrics_table,
            metrics_json,
            reference_preview,
            submission_preview,
            metrics_download,
        ],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        ssr_mode=False,
    )
