"""
Generate the 1-Click Colab Full-Pipeline Demo Notebook (`notebooks/CSE713_Full_Pipeline.ipynb`).

Runs the complete end-to-end CSE713 Multimodal PCFG CCTV Tracking Pipeline on Google Colab
(GPU T4 or CPU) directly from the public GitHub repo (`tanvir-dev2000/multimodal-pcfg-mot`)
and Google Drive (`CSE713_Project/`), producing:
  - Calibrated Multimodal PCFG stitched MOT 1.1 tracks
  - Vector SVG CKY derivation parse trees rendered inline
  - Live Before vs. After side-by-side comparison demo video
  - Runtime telemetry & optional GT evaluation
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_NB = ROOT_DIR / "notebooks" / "CSE713_Full_Pipeline.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def main() -> None:
    cells = [
        md_cell(
            """
# CSE713: End-to-End Multimodal PCFG CCTV Tracking Pipeline

Runs the complete calibrated production pipeline on any Dhaka DMP CCTV video (or custom video + audio):
1. **Stage 1 (Vision):** Trained 17-class Dhaka `YOLO26s` detector (`yolo26s_dhaka_best.pt`) + `ByteTrack`.
2. **Stage 2 (Audio):** Trained 4 kHz low-pass Dhaka `RandomForest` acoustic symbolizer (`dhaka_audio_symbolizer.joblib`), with automatic Visual-Only fallback if the video has no audio.
3. **Stage 3 (Syntactic Stitching):** Calibrated Multimodal CNF `PCFG` (`dhaka_multimodal_pcfg.json`) with bottom-up CKY Viterbi parsing + Hungarian global multi-impersonation resolution.
4. **Stage 4 (Explainability & Demo):** Vector `.svg` CKY parse trees, MOT 1.1 tracks, telemetry report, and side-by-side Before vs. After MP4 demo video.
"""
        ),
        code_cell(
            """
# 1. Mount Google Drive & Clone/Update the Project Repository
from google.colab import drive
drive.mount('/content/drive')

import os, subprocess
REPO_DIR = '/content/multimodal-pcfg-mot'
if not os.path.exists(REPO_DIR):
    subprocess.run(['git', 'clone', 'https://github.com/tanvir-dev2000/multimodal-pcfg-mot.git', REPO_DIR], check=True)
else:
    subprocess.run(['git', '-C', REPO_DIR, 'pull', '--ff-only'], check=True)

%cd /content/multimodal-pcfg-mot
!pip install -q ultralytics "scikit-learn==1.6.1" librosa soundfile lap imageio-ffmpeg
"""
        ),
        code_cell(
            """
# 2. Configure Input CCTV Video, Audio Source, and Clip Window
from pathlib import Path
import sys
sys.path.insert(0, '/content/multimodal-pcfg-mot')
from pipeline import MultimodalTrackingPipeline, PipelineConfig

DRIVE_ROOT = Path('/content/drive/MyDrive/CSE713_Project')

# Example: Center-pole occlusion clip from DMP ch093 (666s -> 696s) + Dhaka traffic audio
VIDEO_PATH = DRIVE_ROOT / 'DMP_Videos' / 'ch093_20250901152012_002.mp4'
AUDIO_PATH = DRIVE_ROOT / 'Audio' / 'NoisySoundBD' / 'traffic'  # Set None to test silent Visual-Only fallback
OUT_DIR = Path('/content/pipeline_outputs')

cfg = PipelineConfig(
    video_path=VIDEO_PATH,
    audio_input=AUDIO_PATH if AUDIO_PATH.exists() else None,
    out_dir=OUT_DIR,
    seq_name='ch093_win5_full_demo',
    start_sec=666.0,
    end_sec=696.0,
    target_fps=10.0,
    camera_preset='ch093',
    device='auto',         # Automatically uses T4 GPU on Colab or CPU locally
    render_video=True,
    export_cvat_zip=True,
)
result = MultimodalTrackingPipeline(cfg).run()
print(result)
"""
        ),
        code_cell(
            """
# 3. Inspect Summary Report & Inline Vector SVG CKY Parse Trees
from IPython.display import display, Markdown, SVG

display(Markdown(Path(result.artifacts['pipeline_summary_md']).read_text()))

svg_trees = result.artifacts.get('parse_tree_svgs', [])
print(f"Generated {len(svg_trees)} scalable vector SVG CKY derivation trees:")
for sp in svg_trees[:3]:
    display(SVG(filename=sp))
"""
        ),
        code_cell(
            """
# 4. Preview Side-by-Side Before (Raw ByteTrack) vs. After (Calibrated Multimodal PCFG) Video
import subprocess
from IPython.display import Video

raw_mp4 = Path(result.artifacts['side_by_side_mp4'])
web_mp4 = raw_mp4.with_name(raw_mp4.stem + '_h264.mp4')
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(raw_mp4), '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', str(web_mp4)], check=True)
Video(str(web_mp4), embed=True, width=960)
"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": cells,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"[NOTEBOOK] Generated {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
