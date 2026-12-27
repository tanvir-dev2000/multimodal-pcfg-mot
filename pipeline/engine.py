"""
Core End-to-End Multimodal PCFG Tracking Engine.

Supports:
  - Raw CCTV video (.mp4/.avi/.mov) -> YOLO26s + ByteTrack -> Audio Symbolizer -> Calibrated PCFG
  - Pre-computed MOT 1.1 input (--raw-mot) for fast stitching / benchmarking without re-running YOLO
  - Automatic CPU / CUDA device selection + optional ONNX Runtime CPU acceleration
  - Graceful error handling & fallback: silent videos automatically fall back to Visual-Only PCFG
  - Full telemetry (per-stage latency, FPS, tracklet consolidation, multi-impersonation counts)
  - Optional MOT evaluation (HOTA, DetA, AssA, IDF1, MOTA, IDSW) & baseline comparison if GT is supplied
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from prototype.baselines import HMMStitcher, KalmanStitcher, MarkovStitcher, NGramStitcher
from prototype.mot_io import (
    DHAKA_17_CLASSES,
    Detection,
    export_cvat_mot11_zip,
    read_mot_txt,
    write_mot_txt,
)
from prototype.mot_metrics import evaluate_mot
from prototype.pcfg_stitcher import (
    MultimodalPCFGStitcher,
    StitchCandidate,
    render_parse_tree_ascii,
    render_parse_tree_svg,
)
from prototype.symbolizer import AcousticEvent, AudioTimeline

ROOT_DIR = Path(__file__).resolve().parents[1]

CAMERA_OCCLUDER_PRESETS: Dict[str, List[Tuple[float, float, float, float]]] = {
    "ch093": [(920.0, 0.0, 90.0, 1080.0)],
}


@dataclass
class PipelineConfig:
    """Configuration for an end-to-end Multimodal PCFG tracking run."""

    video_path: Optional[Path] = None
    raw_mot_path: Optional[Path] = None
    out_dir: Path = field(default_factory=lambda: ROOT_DIR / "pipeline_outputs" / "run")
    seq_name: Optional[str] = None

    # Models
    yolo_weights: Path = field(
        default_factory=lambda: ROOT_DIR / "yolo_outputs" / "best_weights" / "yolo26s_dhaka_best.pt"
    )
    audio_model: Path = field(
        default_factory=lambda: ROOT_DIR / "models" / "audio" / "dhaka_audio_symbolizer.joblib"
    )
    pcfg_multimodal_model: Path = field(
        default_factory=lambda: ROOT_DIR / "models" / "pcfg" / "dhaka_multimodal_pcfg.json"
    )
    pcfg_visual_model: Path = field(
        default_factory=lambda: ROOT_DIR / "models" / "pcfg" / "dhaka_visual_only_pcfg.json"
    )

    # Audio options
    audio_input: Optional[Path] = None       # File or directory of .m4a/.wav/.mp3 clips
    use_audio: bool = True
    audio_window_sec: float = 5.0

    # Video / Detector options
    start_sec: float = 0.0
    end_sec: Optional[float] = None
    target_fps: float = 10.0
    conf_threshold: float = 0.30
    imgsz: int = 640
    tracker_yaml: str = "bytetrack.yaml"
    device: str = "auto"                     # "auto" | "cpu" | "0"
    use_onnx: bool = False

    # PCFG options
    max_gap_sec: float = 5.0
    llr_threshold: Optional[float] = None    # None -> use calibrated threshold from JSON
    interpolate_gaps: bool = True
    static_occluders: List[Tuple[float, float, float, float]] = field(default_factory=list)
    camera_preset: Optional[str] = None

    # Outputs & evaluation
    render_video: bool = True
    export_cvat_zip: bool = False
    gt_mot_path: Optional[Path] = None
    run_baselines: bool = False


@dataclass
class PipelineResult:
    """Structured summary returned by MultimodalTrackingPipeline.run()."""

    seq_name: str
    out_dir: str
    mode_used: str                           # "multimodal" | "visual_only_fallback" | "visual_only_requested"
    audio_source: str
    device_used: str
    backend_used: str
    frames_processed: int
    effective_fps: float
    raw_boxes: int
    raw_unique_ids: int
    stitched_boxes: int
    stitched_unique_ids: int
    stitches_accepted: int
    multi_impersonation_resolved: int
    timings_ms: Dict[str, float]
    artifacts: Dict[str, Any]
    acoustic_events: List[Dict[str, Any]] = field(default_factory=list)
    evaluation: Optional[Dict[str, Any]] = None


def _resolve_device(device_pref: str) -> str:
    if device_pref != "auto":
        return device_pref
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _maybe_export_onnx(pt_path: Path, imgsz: int = 640) -> Path:
    onnx_path = pt_path.with_suffix(".onnx")
    if onnx_path.exists():
        return onnx_path
    from ultralytics import YOLO
    print(f"[PIPELINE] Exporting {pt_path.name} -> {onnx_path.name} (imgsz={imgsz}) for fast CPU inference...")
    model = YOLO(str(pt_path))
    exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=False))
    return exported


class MultimodalTrackingPipeline:
    """Unified, fault-tolerant end-to-end Multimodal PCFG Tracking Pipeline."""

    def __init__(self, config: PipelineConfig):
        self.cfg = config

    def _collect_audio_timeline(self, video_path: Optional[Path]) -> Tuple[Optional[AudioTimeline], str, bool]:
        """
        Resolve acoustic context timeline with explicit fallback logic:
          1. If use_audio is False -> disabled (Visual-Only).
          2. If audio_input file/dir exists -> run trained Dhaka 4 kHz RandomForest symbolizer.
          3. Else if video_path exists -> attempt decoding embedded audio stream from video.
          4. If no valid audio stream exists -> return None (graceful Visual-Only fallback).
        """
        if not self.cfg.use_audio:
            return None, "disabled_by_user", False

        if not self.cfg.audio_model.exists():
            print(f"[WARN] Audio model missing ({self.cfg.audio_model}); falling back to Visual-Only PCFG.")
            return None, "missing_audio_model_fallback", False

        audio_files: List[Path] = []
        source_label = "none"
        if self.cfg.audio_input is not None:
            ap = Path(self.cfg.audio_input)
            if ap.is_dir():
                exts = {".m4a", ".wav", ".mp3", ".flac", ".ogg"}
                all_files = sorted([p for p in ap.iterdir() if p.is_file() and p.suffix.lower() in exts])
                # Cap directory decoding to clips needed to cover the video window cleanly
                clip_dur = (
                    (self.cfg.end_sec - self.cfg.start_sec)
                    if (self.cfg.end_sec is not None and self.cfg.end_sec > self.cfg.start_sec)
                    else 60.0
                )
                max_clips = max(4, int(clip_dur / max(self.cfg.audio_window_sec, 1.0)) + 2)
                audio_files = all_files[:max_clips]
                source_label = f"directory:{ap.name} ({len(audio_files)}/{len(all_files)} clips)"
            elif ap.is_file():
                audio_files = [ap]
                source_label = f"file:{ap.name}"
            else:
                print(f"[WARN] Audio path not found: {ap}; checking video audio / fallback.")

        if not audio_files and video_path is not None and video_path.is_file():
            audio_files = [video_path]
            source_label = f"embedded_video_audio:{video_path.name}"

        if not audio_files:
            return None, "no_audio_available_fallback", False

        try:
            tl = AudioTimeline.from_trained_symbolizer(
                audio_paths=audio_files,
                model_joblib_path=self.cfg.audio_model,
                window_sec=self.cfg.audio_window_sec,
            )
            if tl.events:
                return tl, source_label, True
            print(f"[INFO] No audio stream decoded from {source_label}; falling back cleanly to Visual-Only PCFG.")
            return None, f"silent_or_no_stream_fallback ({source_label})", False
        except Exception as exc:
            print(f"[WARN] Audio symbolization error ({exc}); falling back cleanly to Visual-Only PCFG.")
            return None, f"audio_error_fallback ({type(exc).__name__})", False

    def _run_stage1_yolo_bytetrack(
        self,
        video_path: Path,
        seq_dir: Path,
        seq_name: str,
        device: str,
    ) -> Tuple[List[Detection], Path, float, int, Tuple[int, int], List[str], str]:
        """Run Stage 1: Frame sampling + YOLO26s detection + ByteTrack association."""
        import cv2
        from ultralytics import YOLO

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open input video: {video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src_dur = total_src_frames / max(src_fps, 1e-6)
        stop_sec = min(self.cfg.end_sec, src_dur) if self.cfg.end_sec is not None else src_dur
        if stop_sec <= self.cfg.start_sec:
            cap.release()
            raise ValueError(f"Invalid clip window: start_sec={self.cfg.start_sec}, end_sec={stop_sec}")

        stride = max(1, int(round(src_fps / max(self.cfg.target_fps, 1.0))))
        actual_fps = src_fps / stride
        start_frame = max(0, int(round(self.cfg.start_sec * src_fps)))
        end_frame = min(total_src_frames, int(round(stop_sec * src_fps)))

        weights_to_use = self.cfg.yolo_weights
        backend_used = "pytorch"
        if self.cfg.use_onnx and device == "cpu":
            weights_to_use = _maybe_export_onnx(self.cfg.yolo_weights, imgsz=self.cfg.imgsz)
            backend_used = "onnxruntime"

        model = YOLO(str(weights_to_use), task="detect")
        model_names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
        is_dhaka_17 = len(model_names) == len(DHAKA_17_CLASSES)
        label_list = DHAKA_17_CLASSES if is_dhaka_17 else [str(model_names[i]) for i in sorted(model_names.keys())]

        sampled_clip_mp4 = seq_dir / f"{seq_name}_sampled.mp4"
        writer = None
        if self.cfg.render_video or self.cfg.export_cvat_zip:
            writer = cv2.VideoWriter(
                str(sampled_clip_mp4),
                cv2.VideoWriter_fourcc(*"mp4v"),
                actual_fps,
                (width, height),
            )

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        detections: List[Detection] = []
        out_frame_idx = 0
        src_idx = start_frame

        while src_idx < end_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if (src_idx - start_frame) % stride == 0:
                out_frame_idx += 1
                if writer is not None:
                    writer.write(frame)
                results = model.track(
                    frame,
                    persist=True,
                    tracker=self.cfg.tracker_yaml,
                    conf=self.cfg.conf_threshold,
                    imgsz=self.cfg.imgsz,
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
                        w_box = float(x2 - x1)
                        h_box = float(y2 - y1)
                        if w_box < 2.0 or h_box < 2.0:
                            continue
                        detections.append(
                            Detection(
                                frame=out_frame_idx,
                                track_id=int(tid),
                                x=float(max(0.0, x1)),
                                y=float(max(0.0, y1)),
                                w=w_box,
                                h=h_box,
                                conf=float(cf),
                                class_id=int(cid) + 1,
                                visibility=1.0,
                            )
                        )
            src_idx += 1

        cap.release()
        if writer is not None:
            writer.release()

        return detections, sampled_clip_mp4, actual_fps, out_frame_idx, (width, height), label_list, backend_used

    def _render_side_by_side(
        self,
        clip_mp4: Path,
        raw_dets: List[Detection],
        stitched_dets: List[Detection],
        accepted: List[StitchCandidate],
        audio_tl: Optional[AudioTimeline],
        mode_used: str,
        out_mp4: Path,
        fps: float,
    ) -> Path:
        """Render clean 1920x540 Before (Raw ByteTrack) vs. After (Calibrated PCFG) comparison MP4."""
        import cv2

        cap = cv2.VideoCapture(str(clip_mp4))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open sampled clip for rendering: {clip_mp4}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        half_w, half_h = 960, 540
        sx, sy = half_w / max(w, 1), half_h / max(h, 1)

        raw_by_f: Dict[int, List[Detection]] = {}
        for d in raw_dets:
            raw_by_f.setdefault(d.frame, []).append(d)
        st_by_f: Dict[int, List[Detection]] = {}
        for d in stitched_dets:
            st_by_f.setdefault(d.frame, []).append(d)

        stitched_root_ids = {c.pre_id for c in accepted}
        palette = [
            (37, 99, 235), (22, 163, 74), (217, 119, 6), (147, 51, 234),
            (220, 38, 38), (8, 145, 178), (219, 39, 119), (79, 70, 229),
        ]

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (half_w * 2, half_h))

        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            f_idx += 1
            base = cv2.resize(frame, (half_w, half_h))
            left = base.copy()
            right = base.copy()

            def _draw(img, dets: List[Detection], banner: str, highlight_stitched: bool) -> None:
                cv2.rectangle(img, (0, 0), (half_w, 38), (15, 23, 42), -1)
                cv2.putText(img, banner, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
                for d in dets:
                    x1, y1 = int(d.x * sx), int(d.y * sy)
                    x2, y2 = int((d.x + d.w) * sx), int((d.y + d.h) * sy)
                    col = palette[d.track_id % len(palette)]
                    thick = 3 if (highlight_stitched and d.track_id in stitched_root_ids) else 2
                    if d.visibility == 0.0:
                        col = (212, 182, 6)  # Crisp BGR cyan for occlusion-bridged box
                    cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
                    lbl = f"ID:{d.track_id} {d.class_name}"
                    if d.visibility == 0.0:
                        lbl += " [OCC-STITCH]"
                    (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                    ly = max(54, y1 - 4)
                    cv2.rectangle(img, (x1, ly - th - 4), (x1 + tw + 6, ly + 2), (15, 23, 42), -1)
                    cv2.putText(img, lbl, (x1 + 3, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

            if audio_tl is not None and mode_used == "multimodal":
                a_sym, a_conf = audio_tl.symbol_at_time(f_idx / max(src_fps, 1e-6))
                aud_tag = f"Audio: {a_sym} ({a_conf:.2f})"
            else:
                aud_tag = "Audio: Visual-Only"

            _draw(left, raw_by_f.get(f_idx, []), f"BEFORE: Raw ByteTrack | Frame {f_idx}", False)
            _draw(
                right,
                st_by_f.get(f_idx, []),
                f"AFTER: Calibrated PCFG | {aud_tag} | Stitches: {len(accepted)}",
                True,
            )
            writer.write(cv2.hconcat([left, right]))

        cap.release()
        writer.release()
        return out_mp4

    @staticmethod
    def _transcode_h264(src_mp4: Path) -> Optional[Path]:
        """Transcode OpenCV mp4v output to browser-native H.264 (libx264 + faststart) for HTML5 playback."""
        import shutil
        import subprocess

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_bin = None
        if ffmpeg_bin is None:
            return None
        dst_mp4 = src_mp4.with_name(src_mp4.stem + "_web_h264.mp4")
        cmd = [
            ffmpeg_bin, "-y", "-v", "error", "-i", str(src_mp4),
            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            "-crf", "23", "-movflags", "+faststart", str(dst_mp4),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return dst_mp4 if (proc.returncode == 0 and dst_mp4.exists()) else None

    def run(self) -> PipelineResult:
        """Execute all pipeline stages end-to-end and return structured results."""
        t_total_start = time.perf_counter()
        if self.cfg.video_path is None and self.cfg.raw_mot_path is None:
            raise ValueError("Provide either `video_path` (full end-to-end) or `raw_mot_path` (pre-tracked MOT 1.1).")

        seq_name = self.cfg.seq_name or (
            self.cfg.video_path.stem if self.cfg.video_path is not None else self.cfg.raw_mot_path.stem
        )
        seq_dir = Path(self.cfg.out_dir) / seq_name
        seq_dir.mkdir(parents=True, exist_ok=True)
        device_used = _resolve_device(self.cfg.device)

        timings_ms: Dict[str, float] = {}
        artifacts: Dict[str, Any] = {}

        # --- Stage 1: Visual Detection + ByteTrack (or load existing raw MOT) ---
        t0 = time.perf_counter()
        sampled_clip: Optional[Path] = self.cfg.video_path
        label_list = DHAKA_17_CLASSES
        dims = (1920, 1080)
        backend_used = "precomputed_mot"

        if self.cfg.raw_mot_path is not None:
            raw_dets = read_mot_txt(self.cfg.raw_mot_path)
            actual_fps = self.cfg.target_fps
            frames_processed = max((d.frame for d in raw_dets), default=0)
        else:
            assert self.cfg.video_path is not None
            (
                raw_dets,
                sampled_clip,
                actual_fps,
                frames_processed,
                dims,
                label_list,
                backend_used,
            ) = self._run_stage1_yolo_bytetrack(
                video_path=self.cfg.video_path,
                seq_dir=seq_dir,
                seq_name=seq_name,
                device=device_used,
            )
        timings_ms["stage1_detect_track_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_mot_out = write_mot_txt(raw_dets, seq_dir / f"{seq_name}_raw_bytetrack.txt")
        artifacts["raw_mot_txt"] = str(raw_mot_out)

        # --- Stage 2: Acoustic Context Symbolization ---
        t1 = time.perf_counter()
        audio_tl, audio_source, has_audio = self._collect_audio_timeline(self.cfg.video_path)
        timings_ms["stage2_audio_symbolizer_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        if not self.cfg.use_audio:
            mode_used = "visual_only_requested"
        elif has_audio:
            mode_used = "multimodal"
        else:
            mode_used = "visual_only_fallback"

        # --- Stage 3: Calibrated PCFG Tracklet Stitching ---
        t2 = time.perf_counter()
        occluders = list(self.cfg.static_occluders)
        if self.cfg.camera_preset and self.cfg.camera_preset in CAMERA_OCCLUDER_PRESETS:
            occluders.extend(CAMERA_OCCLUDER_PRESETS[self.cfg.camera_preset])

        pcfg_model_path = self.cfg.pcfg_multimodal_model if has_audio else self.cfg.pcfg_visual_model
        if pcfg_model_path.exists():
            stitcher = MultimodalPCFGStitcher.load_json(
                pcfg_model_path,
                fps=actual_fps,
                max_gap_sec=self.cfg.max_gap_sec,
                llr_threshold=self.cfg.llr_threshold,
                use_audio=has_audio,
                static_occluder_boxes=occluders,
            )
            artifacts["pcfg_model_loaded"] = str(pcfg_model_path)
        else:
            print(f"[WARN] Calibrated PCFG model not found at {pcfg_model_path}; using default prior grammar.")
            stitcher = MultimodalPCFGStitcher(
                fps=actual_fps,
                max_gap_sec=self.cfg.max_gap_sec,
                llr_threshold=self.cfg.llr_threshold if self.cfg.llr_threshold is not None else 2.0,
                use_audio=has_audio,
                static_occluder_boxes=occluders,
            )
            artifacts["pcfg_model_loaded"] = "default_prior"

        stitched_dets, accepted, id_map = stitcher.stitch(
            raw_dets,
            audio_timeline=audio_tl,
            interpolate_gaps=self.cfg.interpolate_gaps,
        )
        timings_ms["stage3_pcfg_stitch_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

        stitched_mot_out = write_mot_txt(stitched_dets, seq_dir / f"{seq_name}_stitched_pcfg.txt")
        artifacts["stitched_mot_txt"] = str(stitched_mot_out)

        if self.cfg.export_cvat_zip:
            cvat_zip = export_cvat_mot11_zip(
                detections=stitched_dets,
                zip_path=seq_dir / f"{seq_name}_stitched_cvat_mot11.zip",
                seq_name=seq_name,
                fps=actual_fps,
                seq_length=frames_processed,
                img_width=dims[0],
                img_height=dims[1],
                class_names=label_list,
            )
            artifacts["cvat_mot11_zip"] = str(cvat_zip)

        # --- Stage 4: Syntactic XAI Vector SVG Parse Trees & Audit Log ---
        t3 = time.perf_counter()
        tree_dir = seq_dir / "parse_trees"
        tree_dir.mkdir(parents=True, exist_ok=True)
        tree_paths: List[str] = []
        decision_records: List[Dict[str, Any]] = []
        for idx, cand in enumerate(accepted, start=1):
            svg_p = tree_dir / f"parse_tree_{idx:02d}_t{cand.pre_id}_to_t{cand.post_id}.svg"
            render_parse_tree_svg(cand, out_svg_path=svg_p)
            tree_paths.append(str(svg_p))
            decision_records.append({
                "stitch_index": idx,
                "pre_id": cand.pre_id,
                "post_id": cand.post_id,
                "pre_class": cand.pre_class,
                "post_class": cand.post_class,
                "gap_frames": cand.gap_frames,
                "gap_sec": cand.gap_sec,
                "regime": cand.regime,
                "llr": cand.llr,
                "composite_score": cand.composite_score,
                "tokens": cand.tokens,
                "multi_impersonation_resolved": cand.is_same_class_impersonation_risk,
                "diagnostics": cand.diagnostics,
                "parse_tree_svg": str(svg_p),
                "parse_tree_ascii": render_parse_tree_ascii(cand.parse_tree),
            })
        decisions_json = seq_dir / "stitch_decisions.json"
        decisions_json.write_text(json.dumps(decision_records, indent=2), encoding="utf-8")
        artifacts["stitch_decisions_json"] = str(decisions_json)
        artifacts["parse_tree_svgs"] = tree_paths
        timings_ms["stage4_xai_trees_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)

        # --- Optional Side-by-Side Demo Video ---
        if self.cfg.render_video and sampled_clip is not None and sampled_clip.exists():
            t4 = time.perf_counter()
            demo_mp4 = self._render_side_by_side(
                clip_mp4=sampled_clip,
                raw_dets=raw_dets,
                stitched_dets=stitched_dets,
                accepted=accepted,
                audio_tl=audio_tl,
                mode_used=mode_used,
                out_mp4=seq_dir / f"{seq_name}_side_by_side_demo.mp4",
                fps=actual_fps,
            )
            artifacts["side_by_side_mp4"] = str(demo_mp4)
            web_mp4 = self._transcode_h264(demo_mp4)
            if web_mp4 is not None:
                artifacts["side_by_side_web_mp4"] = str(web_mp4)
            timings_ms["stage5_video_render_ms"] = round((time.perf_counter() - t4) * 1000.0, 2)

        # --- Optional MOT Ground-Truth Evaluation (+ Baselines) ---
        evaluation: Optional[Dict[str, Any]] = None
        if self.cfg.gt_mot_path is not None and Path(self.cfg.gt_mot_path).exists():
            gt_dets = read_mot_txt(self.cfg.gt_mot_path)
            stitched_no_interp, _, _ = stitcher.stitch(raw_dets, audio_timeline=audio_tl, interpolate_gaps=False)
            evaluation = {
                "raw_bytetrack": evaluate_mot(gt_dets, raw_dets, compute_hota=True),
                "calibrated_pcfg": evaluate_mot(gt_dets, stitched_no_interp, compute_hota=True),
            }
            if self.cfg.run_baselines:
                for b_name, b_obj in [
                    ("kalman", KalmanStitcher(fps=actual_fps, max_gap_sec=self.cfg.max_gap_sec)),
                    ("markov", MarkovStitcher(fps=actual_fps, max_gap_sec=self.cfg.max_gap_sec)),
                    ("ngram", NGramStitcher(fps=actual_fps, max_gap_sec=self.cfg.max_gap_sec)),
                    ("hmm", HMMStitcher(fps=actual_fps, max_gap_sec=self.cfg.max_gap_sec)),
                ]:
                    b_dets, _, _ = b_obj.stitch(raw_dets, audio_timeline=audio_tl, interpolate_gaps=False)
                    evaluation[b_name] = evaluate_mot(gt_dets, b_dets, compute_hota=True)

        timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)

        result = PipelineResult(
            seq_name=seq_name,
            out_dir=str(seq_dir),
            mode_used=mode_used,
            audio_source=audio_source,
            device_used=device_used,
            backend_used=backend_used,
            frames_processed=frames_processed,
            effective_fps=round(actual_fps, 2),
            raw_boxes=len(raw_dets),
            raw_unique_ids=len({d.track_id for d in raw_dets}),
            stitched_boxes=len(stitched_dets),
            stitched_unique_ids=len({d.track_id for d in stitched_dets}),
            stitches_accepted=len(accepted),
            multi_impersonation_resolved=sum(1 for c in accepted if c.is_same_class_impersonation_risk),
            timings_ms=timings_ms,
            artifacts=artifacts,
            acoustic_events=[
                {
                    "start_sec": round(ev.start_sec, 2),
                    "end_sec": round(ev.end_sec, 2),
                    "symbol": ev.symbol,
                    "predicted_class": ev.predicted_class,
                    "confidence": round(ev.confidence, 3),
                    "rms_db": round(ev.rms_db, 2),
                }
                for ev in (audio_tl.events if audio_tl is not None else [])
            ],
            evaluation=evaluation,
        )

        # Save JSON & human-readable Markdown report
        report_json = seq_dir / "pipeline_report.json"
        report_json.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        artifacts["pipeline_report_json"] = str(report_json)

        md_lines = [
            f"# CSE713 Full Pipeline Report — `{seq_name}`",
            "",
            f"- **Mode:** `{mode_used}` | **Audio Source:** `{audio_source}`",
            f"- **Compute:** `device={device_used}` | `backend={backend_used}`",
            f"- **Frames Processed:** `{frames_processed:,}` @ `{actual_fps:.2f}` FPS",
            f"- **Track Consolidation:** `{result.raw_unique_ids:,}` raw IDs -> `{result.stitched_unique_ids:,}` stitched IDs (`{result.stitches_accepted}` accepted stitches, `{result.multi_impersonation_resolved}` multi-impersonation conflicts resolved)",
            "",
            "## Stage Runtime Telemetry",
            "| Stage | Runtime (ms) |",
            "| --- | ---: |",
        ]
        for k, v in timings_ms.items():
            md_lines.append(f"| `{k}` | {v:,.2f} |")

        if audio_tl is not None and audio_tl.events:
            md_lines.extend([
                "",
                "## Acoustic Context Timeline (4 kHz Dhaka RandomForest)",
                "| Start (s) | End (s) | Symbol | Predicted Class | Confidence | RMS (dB) |",
                "| ---: | ---: | --- | --- | ---: | ---: |",
            ])
            for ev in audio_tl.events:
                md_lines.append(
                    f"| {ev.start_sec:.1f} | {ev.end_sec:.1f} | `{ev.symbol}` | `{ev.predicted_class}` | {ev.confidence:.3f} | {ev.rms_db:.2f} |"
                )

        if evaluation:
            md_lines.extend([
                "",
                "## MOT Ground-Truth Evaluation",
                "| Method | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | SameClass IDSW |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for m_name, metrics in evaluation.items():
                md_lines.append(
                    f"| `{m_name}` | {metrics['HOTA']:.2f} | {metrics['DetA']:.2f} | {metrics['AssA']:.2f} | "
                    f"{metrics['IDF1']:.2f} | {metrics['MOTA']:.2f} | {metrics['IDSW']:,} | {metrics['SameClass_IDSW']:,} |"
                )

        report_md = seq_dir / "pipeline_summary.md"
        report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        artifacts["pipeline_summary_md"] = str(report_md)
        return result
