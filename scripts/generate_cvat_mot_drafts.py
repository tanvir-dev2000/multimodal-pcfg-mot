r"""
Generate 10 FPS trimmed DMP CCTV clips and ready-to-import CVAT MOT 1.1 draft zips
using a trained Dhaka YOLO26s checkpoint + ByteTrack.

Examples:
  # Single local clip (e.g., E:\tanvi\CSE713\DMP_Videos\part_1.mp4)
  python scripts/generate_cvat_mot_drafts.py --weights yolo_outputs/best_weights/yolo26s_dhaka_best.pt --video DMP_Videos/part_1.mp4 --out-dir prototype_outputs/cvat_drafts

  # Batch all 7 shortlisted EDA clips from docs/eda_tables/12_dmp_candidate_cvat_clips.csv
  python scripts/generate_cvat_mot_drafts.py --weights yolo_outputs/best_weights/yolo26s_dhaka_best.pt --videos-dir DMP_Videos --shortlist docs/eda_tables/12_dmp_candidate_cvat_clips.csv --out-dir prototype_outputs/cvat_drafts
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prototype.mot_io import (
    DHAKA_17_CLASSES,
    Detection,
    export_cvat_mot11_zip,
    write_mot_txt,
)


def process_clip_to_cvat(
    video_path: Path,
    weights_path: Path,
    out_dir: Path,
    seq_name: str,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    target_fps: float = 10.0,
    conf: float = 0.30,
    imgsz: int = 640,
    tracker: str = "bytetrack.yaml",
    device: Optional[str] = None,
) -> dict:
    """Trim clip at target_fps, run YOLO + ByteTrack, and write CVAT MOT 1.1 zip + raw mot.txt."""
    import cv2
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_dur = total_src_frames / max(src_fps, 1e-6)
    stop_sec = min(end_sec, src_dur) if end_sec is not None else src_dur

    stride = max(1, int(round(src_fps / max(target_fps, 1.0))))
    actual_fps = src_fps / stride
    start_frame = max(0, int(round(start_sec * src_fps)))
    end_frame = min(total_src_frames, int(round(stop_sec * src_fps)))

    seq_dir = out_dir / seq_name
    seq_dir.mkdir(parents=True, exist_ok=True)
    clip_mp4 = seq_dir / f"{seq_name}_10fps.mp4"
    writer = cv2.VideoWriter(
        str(clip_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        actual_fps,
        (width, height),
    )

    model = YOLO(str(weights_path))
    model_names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
    is_dhaka_17 = len(model_names) == len(DHAKA_17_CLASSES)
    label_list = DHAKA_17_CLASSES if is_dhaka_17 else [str(model_names[i]) for i in sorted(model_names.keys())]

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    detections: List[Detection] = []
    out_frame_idx = 0
    src_idx = start_frame

    while src_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        if (src_idx - start_frame) % stride == 0:
            out_frame_idx += 1
            writer.write(frame)
            results = model.track(
                frame,
                persist=True,
                tracker=tracker,
                conf=conf,
                imgsz=imgsz,
                device=device,
                verbose=False,
            )
            r0 = results[0]
            if r0.boxes is not None and r0.boxes.id is not None:
                xyxy = r0.boxes.xyxy.cpu().numpy()
                ids = r0.boxes.id.int().cpu().tolist()
                clss = r0.boxes.cls.int().cpu().tolist()
                confs = r0.boxes.conf.cpu().tolist()
                for (x1, y1, x2, y2), tid, cid, cf in zip(xyxy, ids, clss, confs):
                    detections.append(
                        Detection(
                            frame=out_frame_idx,
                            track_id=int(tid),
                            x=float(max(0.0, x1)),
                            y=float(max(0.0, y1)),
                            w=float(max(1.0, x2 - x1)),
                            h=float(max(1.0, y2 - y1)),
                            conf=float(cf),
                            class_id=int(cid) + 1,  # MOT 1.1 is 1-indexed
                            visibility=1.0,
                        )
                    )
        src_idx += 1

    cap.release()
    writer.release()

    mot_txt = write_mot_txt(detections, seq_dir / f"{seq_name}_bytetrack_raw.txt")
    cvat_zip = export_cvat_mot11_zip(
        detections=detections,
        zip_path=seq_dir / f"{seq_name}_cvat_mot11.zip",
        seq_name=seq_name,
        fps=actual_fps,
        seq_length=out_frame_idx,
        img_width=width,
        img_height=height,
        class_names=label_list,
    )
    unique_ids = len({d.track_id for d in detections})
    print(
        f"[CVAT DRAFT] {seq_name}: {out_frame_idx} frames @ {actual_fps:.1f} FPS | "
        f"{len(detections):,} boxes | {unique_ids} raw track IDs -> {cvat_zip.name}"
    )
    return {
        "seq_name": seq_name,
        "clip_mp4": str(clip_mp4),
        "mot_txt": str(mot_txt),
        "cvat_zip": str(cvat_zip),
        "frames": out_frame_idx,
        "fps": round(actual_fps, 2),
        "boxes": len(detections),
        "unique_ids": unique_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CVAT MOT 1.1 draft zips from DMP CCTV clips.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained YOLO .pt weights (e.g., yolo26s_dhaka_best.pt)")
    parser.add_argument("--video", type=str, default=None, help="Single input CCTV video path")
    parser.add_argument("--videos-dir", type=str, default=None, help="Folder of full DMP videos (used with --shortlist)")
    parser.add_argument("--shortlist", type=str, default=None, help="Path to 12_dmp_candidate_cvat_clips.csv")
    parser.add_argument("--out-dir", type=str, default="prototype_outputs/cvat_drafts", help="Output directory")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start time (seconds) for single --video")
    parser.add_argument("--end-sec", type=float, default=None, help="End time (seconds) for single --video")
    parser.add_argument("--fps", type=float, default=10.0, help="Target sampling FPS for CVAT labeling (default: 10)")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Ultralytics tracker yaml (bytetrack.yaml or botsort.yaml)")
    parser.add_argument("--device", type=str, default=None, help="Device (0, cpu, or auto)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    weights = Path(args.weights).resolve()

    if args.video:
        vp = Path(args.video).resolve()
        process_clip_to_cvat(
            video_path=vp, weights_path=weights, out_dir=out_dir, seq_name=vp.stem,
            start_sec=args.start_sec, end_sec=args.end_sec, target_fps=args.fps,
            conf=args.conf, imgsz=args.imgsz, tracker=args.tracker, device=args.device,
        )
    elif args.shortlist and args.videos_dir:
        vdir = Path(args.videos_dir).resolve()
        with open(args.shortlist, encoding="utf-8") as fh:
            for idx, row in enumerate(csv.DictReader(fh), start=1):
                vp = vdir / row["Video"]
                if not vp.exists():
                    print(f"[SKIP] Missing video: {vp}")
                    continue
                seq_name = f"{row['Channel']}_win{idx}_{int(float(row['Start_Sec']))}s"
                process_clip_to_cvat(
                    video_path=vp, weights_path=weights, out_dir=out_dir, seq_name=seq_name,
                    start_sec=float(row["Start_Sec"]), end_sec=float(row["End_Sec"]),
                    target_fps=args.fps, conf=args.conf, imgsz=args.imgsz,
                    tracker=args.tracker, device=args.device,
                )
    else:
        raise SystemExit("Provide either `--video <path>` or both `--videos-dir <dir> --shortlist <csv>`.")


if __name__ == "__main__":
    main()
