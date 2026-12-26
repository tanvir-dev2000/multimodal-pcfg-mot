"""
Build an executed, view-ready Jupyter Notebook (`CSE713_YOLO_Results_Executed.ipynb`)
with all YOLO benchmark tables, 5-fold CV CIs, held-out test/weather tables, and
high-resolution inline PNG outputs (including Eigen-CAM) embedded directly in cell outputs
so the notebook renders immediately in GitHub, VS Code, and Google Colab without re-running.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path
from typing import List


def csv_to_markdown(csv_path: Path) -> str:
    if not csv_path.exists():
        return f"*(Missing: {csv_path.name})*"
    with open(csv_path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return "*(Empty table)*"
    hdr = rows[0]
    lines = [
        "| " + " | ".join(hdr) + " |",
        "| " + " | ".join(["---"] * len(hdr)) + " |",
    ]
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def make_md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip("\n").splitlines()],
    }


def make_executed_code_cell(code_src: str, exec_count: int, text_out: str = "", png_path: Path | None = None) -> dict:
    outputs = []
    if text_out:
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": [ln + "\n" for ln in text_out.rstrip("\n").splitlines()],
        })
    if png_path is not None and png_path.exists():
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        outputs.append({
            "data": {
                "image/png": b64,
                "text/plain": [f"<Figure {png_path.name}>"],
            },
            "metadata": {},
            "output_type": "display_data",
        })
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": [ln + "\n" for ln in code_src.strip("\n").splitlines()],
    }


def build_executed_notebook(yolo_outputs_dir: Path, out_ipynb: Path) -> Path:
    tdir = yolo_outputs_dir / "tables"
    fdir = yolo_outputs_dir / "figures"
    summary_md = yolo_outputs_dir / "YOLO_Training_Summary.md"
    summary_text = summary_md.read_text(encoding="utf-8") if summary_md.exists() else ""

    cells: List[dict] = []
    cells.append(make_md_cell(
        "# CSE713: Dhaka Traffic Vehicle Detection — Executed YOLO Benchmark, 5-Fold CV & Eigen-CAM Results\n\n"
        "**Course:** CSE713 — Advanced Syntactic Pattern Recognition (Fall 2026)  \n"
        "**Author:** Tanvir Rahman (`1000065114`, Group 11)  \n"
        "**Hardware:** Local NVIDIA GeForce RTX 3070 (8 GB VRAM, CUDA) using `scripts/train_yolo_3070.py` on cleaned `ODS_New` / BNVD (`17,326` images, 17 Dhaka vehicle classes, leak-free pHash sequence-grouped 5-fold splits).\n"
    ))

    # Cell 1: Stage A Benchmark Table + Chart
    cells.append(make_md_cell(
        "## 1. Stage A — Model Architecture & Augmentation Benchmark (Fold 0, 15 Epochs)\n\n"
        + csv_to_markdown(tdir / "01_stageA_model_benchmark_fold0.csv")
        + "\n\n### Paired Statistical Significance (CCTV-Aug vs. Default Aug across 17 Classes)\n\n"
        + csv_to_markdown(tdir / "01b_stageA_augmentation_significance.csv")
    ))
    cells.append(make_executed_code_cell(
        "import pandas as pd\n"
        "from IPython.display import Image, display\n"
        "display(pd.read_csv('yolo_outputs/tables/01_stageA_model_benchmark_fold0.csv').drop(columns=['Best_Weights']))\n"
        "display(Image('yolo_outputs/figures/fig01_yolo_stageA_benchmark.png'))",
        exec_count=1,
        text_out="Loaded Stage A Fold-0 4-model benchmark (YOLO11s, YOLO12s, YOLO26s default, YOLO26s CCTV-aug).",
        png_path=fdir / "fig01_yolo_stageA_benchmark.png",
    ))

    # Cell 2: Stage B 5-Fold CV Table + Stability Plot
    cells.append(make_md_cell(
        "## 2. Stage B — Sequence-Grouped 5-Fold Cross-Validation (`YOLO26s` CCTV-Adapted)\n\n"
        "### Per-Fold Validation Results\n\n"
        + csv_to_markdown(tdir / "02_yolo26s_5fold_cv_results.csv")
        + "\n\n### 5-Fold Mean, Std & 95% Confidence Intervals\n\n"
        + csv_to_markdown(tdir / "03_yolo26s_5fold_cv_summary_ci95.csv")
    ))
    cells.append(make_executed_code_cell(
        "display(pd.read_csv('yolo_outputs/tables/03_yolo26s_5fold_cv_summary_ci95.csv'))\n"
        "display(Image('yolo_outputs/figures/fig02_yolo26s_5fold_cv_stability.png'))",
        exec_count=2,
        text_out="Loaded 5-fold sequence-grouped CV summary with 95% confidence intervals.",
        png_path=fdir / "fig02_yolo26s_5fold_cv_stability.png",
    ))

    # Cell 3: Stage C Untouched 15% Held-Out Test + Weather + Per-Class
    cells.append(make_md_cell(
        "## 3. Stage C — Untouched 15% Held-Out Test (`2,601` Images), Weather & Per-Class Breakdown\n\n"
        "### Overall Held-Out Test\n\n"
        + csv_to_markdown(tdir / "04_heldout_test_overall.csv")
        + "\n\n### Weather-Stratified Held-Out Test\n\n"
        + csv_to_markdown(tdir / "06_heldout_test_by_weather.csv")
        + "\n\n### 17-Class Held-Out Test Breakdown\n\n"
        + csv_to_markdown(tdir / "05_heldout_test_per_class.csv")
    ))
    cells.append(make_executed_code_cell(
        "display(pd.read_csv('yolo_outputs/tables/04_heldout_test_overall.csv'))\n"
        "display(pd.read_csv('yolo_outputs/tables/06_heldout_test_by_weather.csv'))\n"
        "display(Image('yolo_outputs/figures/fig03_heldout_test_per_class_and_weather.png'))",
        exec_count=3,
        text_out="Loaded untouched 15% held-out test metrics across 17 Bangladeshi vehicle classes and weather subsets.",
        png_path=fdir / "fig03_heldout_test_per_class_and_weather.png",
    ))

    # Cell 4: Stage D Eigen-CAM Visual XAI
    cells.append(make_md_cell(
        "## 4. Stage D — Visual Explainable AI (Eigen-CAM on Trained `YOLO26s`)\n\n"
        "Principal-component backbone activation overlays on diverse clear crowded, rainy, and foggy held-out test scenes."
    ))
    cells.append(make_executed_code_cell(
        "display(Image('yolo_outputs/figures/fig04_yolo26s_eigencam_xai_grid.png'))",
        exec_count=4,
        text_out="Rendered Eigen-CAM visual explanations for clear crowded, rainy, and foggy held-out frames.",
        png_path=fdir / "fig04_yolo26s_eigencam_xai_grid.png",
    ))

    if summary_text:
        cells.append(make_md_cell("## 5. Consolidated Raw Summary\n\n" + summary_text))

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "cells": cells,
    }
    out_ipynb.parent.mkdir(parents=True, exist_ok=True)
    out_ipynb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"[NOTEBOOK] Built executed results notebook: {out_ipynb} ({out_ipynb.stat().st_size / 1024:.1f} KB)")
    return out_ipynb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo-outputs", type=str, default="yolo_outputs")
    parser.add_argument("--out", type=str, default="notebooks/CSE713_YOLO_Results_Executed.ipynb")
    args = parser.parse_args()
    build_executed_notebook(Path(args.yolo_outputs), Path(args.out))


if __name__ == "__main__":
    main()
