r"""
Unified CLI for the CSE713 End-to-End Multimodal PCFG CCTV Tracking Pipeline.

Examples:
  # 1. Full end-to-end run on raw Dhaka CCTV video + real Dhaka audio folder (CPU or GPU auto):
  python scripts/run_full_pipeline.py ^
      --video DMP_Videos/ch093_20250901152012_002.mp4 ^
      --start-sec 666 --end-sec 696 ^
      --audio Audio/NoisySoundBD/traffic ^
      --camera-preset ch093 ^
      --use-onnx

  # 2. Fast re-stitching + GT evaluation on an existing MOT 1.1 file:
  python scripts/run_full_pipeline.py ^
      --raw-mot prototype_outputs/cvat_drafts/ch093_win5_666s/ch093_win5_666s_bytetrack_raw.txt ^
      --gt-mot prototype_outputs/cvat_verified_gt/ch093_win5_666s/gt.txt ^
      --audio Audio/NoisySoundBD/traffic ^
      --camera-preset ch093 ^
      --run-baselines --no-video
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.engine import MultimodalTrackingPipeline, PipelineConfig


def _parse_occluder(spec: str) -> Tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Occluder must be formatted as x,y,w,h (e.g., 920,0,90,1080)")
    return (parts[0], parts[1], parts[2], parts[3])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the CSE713 End-to-End Multimodal PCFG CCTV Tracking Pipeline."
    )
    parser.add_argument("--video", type=str, default=None, help="Input CCTV video path (.mp4/.avi/.mov)")
    parser.add_argument("--raw-mot", type=str, default=None, help="Optional pre-computed ByteTrack MOT 1.1 file")
    parser.add_argument("--audio", type=str, default=None, help="Optional audio file or folder (.m4a/.wav/.mp3)")
    parser.add_argument("--no-audio", action="store_true", help="Force Visual-Only PCFG mode (disable audio)")
    parser.add_argument("--seq-name", type=str, default=None, help="Output sequence name (defaults to input stem)")
    parser.add_argument("--out-dir", type=str, default=str(ROOT_DIR / "pipeline_outputs"), help="Output directory")

    parser.add_argument("--weights", type=str, default=str(ROOT_DIR / "yolo_outputs/best_weights/yolo26s_dhaka_best.pt"))
    parser.add_argument("--audio-model", type=str, default=str(ROOT_DIR / "models/audio/dhaka_audio_symbolizer.joblib"))
    parser.add_argument("--pcfg-model", type=str, default=str(ROOT_DIR / "models/pcfg/dhaka_multimodal_pcfg.json"))
    parser.add_argument("--pcfg-visual-model", type=str, default=str(ROOT_DIR / "models/pcfg/dhaka_visual_only_pcfg.json"))

    parser.add_argument("--start-sec", type=float, default=0.0, help="Clip start time in seconds")
    parser.add_argument("--end-sec", type=float, default=None, help="Clip end time in seconds")
    parser.add_argument("--target-fps", type=float, default=10.0, help="Target processing FPS (default: 10.0)")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference resolution")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: auto | cpu | 0")
    parser.add_argument("--use-onnx", action="store_true", help="Auto-export & run ONNX Runtime on CPU for faster speed")

    parser.add_argument("--max-gap-sec", type=float, default=5.0, help="Max occlusion gap (seconds) to stitch")
    parser.add_argument("--llr-threshold", type=float, default=None, help="Override calibrated LLR threshold")
    parser.add_argument("--camera-preset", type=str, default=None, help="Optional static occluder preset (e.g., ch093)")
    parser.add_argument("--occluder", action="append", type=_parse_occluder, default=[], help="Static occluder x,y,w,h")

    parser.add_argument("--no-video", action="store_true", help="Skip rendering the side-by-side comparison MP4")
    parser.add_argument("--no-interp", action="store_true", help="Disable linear interpolation across occlusion gaps")
    parser.add_argument("--export-cvat-zip", action="store_true", help="Also export stitched tracks as a CVAT MOT 1.1 zip")
    parser.add_argument("--gt-mot", type=str, default=None, help="Optional verified MOT 1.1 GT file for scoring")
    parser.add_argument("--run-baselines", action="store_true", help="When --gt-mot is given, also score Kalman/Markov/N-Gram/HMM")

    args = parser.parse_args()

    cfg = PipelineConfig(
        video_path=Path(args.video) if args.video else None,
        raw_mot_path=Path(args.raw_mot) if args.raw_mot else None,
        out_dir=Path(args.out_dir),
        seq_name=args.seq_name,
        yolo_weights=Path(args.weights),
        audio_model=Path(args.audio_model),
        pcfg_multimodal_model=Path(args.pcfg_model),
        pcfg_visual_model=Path(args.pcfg_visual_model),
        audio_input=Path(args.audio) if args.audio else None,
        use_audio=not args.no_audio,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        target_fps=args.target_fps,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        use_onnx=args.use_onnx,
        max_gap_sec=args.max_gap_sec,
        llr_threshold=args.llr_threshold,
        interpolate_gaps=not args.no_interp,
        static_occluders=list(args.occluder),
        camera_preset=args.camera_preset,
        render_video=not args.no_video,
        export_cvat_zip=args.export_cvat_zip,
        gt_mot_path=Path(args.gt_mot) if args.gt_mot else None,
        run_baselines=args.run_baselines,
    )

    pipe = MultimodalTrackingPipeline(cfg)
    res = pipe.run()

    print("\n" + "=" * 72)
    print(f"CSE713 FULL PIPELINE COMPLETE: {res.seq_name}")
    print("=" * 72)
    print(f"  Mode / Audio   : {res.mode_used} ({res.audio_source})")
    print(f"  Compute        : device={res.device_used} | backend={res.backend_used}")
    print(f"  Frames         : {res.frames_processed:,} @ {res.effective_fps:.2f} FPS")
    print(
        f"  Track IDs      : {res.raw_unique_ids:,} raw -> {res.stitched_unique_ids:,} stitched "
        f"({res.stitches_accepted} stitches, {res.multi_impersonation_resolved} multi-impersonation resolved)"
    )
    print(f"  Total Runtime  : {res.timings_ms['total_ms']:,.1f} ms")
    if res.evaluation:
        r_m = res.evaluation["raw_bytetrack"]
        p_m = res.evaluation["calibrated_pcfg"]
        print(
            f"  MOT Evaluation : Raw ByteTrack HOTA={r_m['HOTA']:.2f} IDF1={r_m['IDF1']:.2f} IDSW={r_m['IDSW']} | "
            f"Calibrated PCFG HOTA={p_m['HOTA']:.2f} IDF1={p_m['IDF1']:.2f} IDSW={p_m['IDSW']}"
        )
    print(f"  Summary Report : {res.artifacts.get('pipeline_summary_md')}")
    if "side_by_side_mp4" in res.artifacts:
        print(f"  Demo Video     : {res.artifacts['side_by_side_mp4']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
