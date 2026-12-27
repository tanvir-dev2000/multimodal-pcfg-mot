"""Multimodal visual-trajectory and Dhaka acoustic symbolizer for PCFG stitching."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .mot_io import DHAKA_17_CLASSES, Detection, Tracklet, bbox_iou

# Empirically derived class-confusion groups from EDA 08_ods_occlusion_matrix_iou03.csv
# (e.g., Car <-> MPV = 123 overlapping pairs; Bicycle <-> Motorbike = 26 pairs; Bus <-> Truck = 7 pairs)
CONFUSABLE_GROUPS: List[Set[str]] = [
    {"Car", "MPV", "Pickup"},
    {"Bicycle", "Motorbike"},
    {"Bus", "Truck", "Leguna"},
    {"CNG", "Easybike"},
    {"Rickshaw", "Van", "ShoppingVan", "Wheelbarrow"},
]


def class_compatibility(cls_a: str, cls_b: str) -> str:
    """Return symbolic class relation between pre- and post-occlusion tracklets."""
    a_low = cls_a.strip().lower()
    b_low = cls_b.strip().lower()
    if a_low == b_low:
        return "C_EXACT"
    for grp in CONFUSABLE_GROUPS:
        grp_low = {g.lower() for g in grp}
        if a_low in grp_low and b_low in grp_low:
            return "C_CONFUSABLE"
    return "C_MISMATCH"


@dataclass
class AcousticEvent:
    """Discrete acoustic context symbol predicted over a time window [start_sec, end_sec]."""

    start_sec: float
    end_sec: float
    symbol: str          # A_TRAFFIC_HIGH | A_TRAFFIC_MOD | A_CONSTRUCTION | A_AMBIENT
    predicted_class: str # traffic | construction_industry | misc
    confidence: float
    rms_db: float = -25.0


class AudioTimeline:
    """Query discrete acoustic tokens aligned to video frames."""

    def __init__(self, events: Optional[Sequence[AcousticEvent]] = None, default_symbol: str = "A_TRAFFIC_MOD"):
        self.events: List[AcousticEvent] = sorted(list(events or []), key=lambda e: e.start_sec)
        self.default_symbol = default_symbol

    def symbol_at_time(self, t_sec: float) -> Tuple[str, float]:
        for ev in self.events:
            if ev.start_sec <= t_sec <= ev.end_sec:
                return ev.symbol, ev.confidence
        if self.events:
            # Nearest event fallback
            nearest = min(self.events, key=lambda e: abs(0.5 * (e.start_sec + e.end_sec) - t_sec))
            return nearest.symbol, nearest.confidence
        return self.default_symbol, 0.50

    def symbol_for_frame_range(self, f_start: int, f_end: int, fps: float) -> Tuple[str, float]:
        t_mid = 0.5 * (f_start + f_end) / max(fps, 1e-6)
        return self.symbol_at_time(t_mid)

    @classmethod
    def from_trained_symbolizer(
        cls,
        audio_paths: Sequence[Path],
        model_joblib_path: Path,
        window_sec: float = 5.0,
        traffic_high_db: float = -20.057,
    ) -> "AudioTimeline":
        """
        Run our trained 4 kHz low-pass Dhaka RandomForest symbolizer (dhaka_audio_symbolizer.joblib)
        on real Dhaka .m4a/.wav/.mp3 clips or video files with embedded audio to emit an aligned
        discrete acoustic symbol stream. Supports native soundfile/librosa decoding plus automatic
        ffmpeg / imageio-ffmpeg fallback, and slices long continuous audio into window_sec chunks.
        """
        import shutil
        import subprocess
        import joblib
        import librosa
        import numpy as np
        from scipy import signal

        bundle = joblib.load(model_joblib_path)
        pipe = bundle["pipeline"]
        le = bundle["label_encoder"]
        feat_cols = bundle["feature_cols"]
        target_sr = int(bundle.get("target_sr", 22050))
        lowpass_hz = float(bundle.get("lowpass_hz", 4000.0))
        sos_lp = signal.butter(4, lowpass_hz, btype="low", fs=target_sr, output="sos")

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_bin = None

        def _decode_audio(ap: Path) -> Optional[np.ndarray]:
            suffix = ap.suffix.lower()
            if suffix in {".wav", ".flac", ".ogg"}:
                try:
                    y_arr, _ = librosa.load(str(ap), sr=target_sr, mono=True)
                    return np.asarray(y_arr, dtype=np.float32)
                except Exception:
                    pass
            if ffmpeg_bin is not None:
                cmd = [
                    ffmpeg_bin, "-v", "error", "-i", str(ap),
                    "-vn", "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "-",
                ]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if proc.returncode == 0 and proc.stdout:
                    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
            # Final fallback to librosa (uses audioread if available)
            try:
                y_arr, _ = librosa.load(str(ap), sr=target_sr, mono=True)
                return np.asarray(y_arr, dtype=np.float32)
            except Exception:
                return None

        def _classify_segment(y_seg: np.ndarray) -> Tuple[str, str, float, float]:
            if len(y_seg) < 2048:
                y_seg = np.pad(y_seg, (0, 2048 - len(y_seg))).astype(np.float32)
            y_lp = signal.sosfiltfilt(sos_lp, y_seg).astype(np.float32)
            rms = librosa.feature.rms(y=y_lp)[0]
            rms_db_frames = 20.0 * np.log10(np.maximum(rms, 1e-8))
            zcr = librosa.feature.zero_crossing_rate(y=y_lp)[0]

            S_mag = np.abs(librosa.stft(y_lp, n_fft=1024, hop_length=512))
            freqs = librosa.fft_frequencies(sr=target_sr, n_fft=1024)
            mask = freqs <= lowpass_hz
            S_use = S_mag[mask, :]
            freqs_use = freqs[mask]

            S_sum = np.sum(S_use, axis=0) + 1e-9
            centroid = np.sum(freqs_use[:, None] * S_use, axis=0) / S_sum
            bandwidth = np.sqrt(np.sum(((freqs_use[:, None] - centroid[None, :]) ** 2) * S_use, axis=0) / S_sum)
            csum = np.cumsum(S_use, axis=0)
            r_idx = np.argmax(csum >= 0.85 * S_sum[None, :], axis=0)
            rolloff = freqs_use[r_idx]
            gmean = np.exp(np.mean(np.log(S_use + 1e-9), axis=0))
            amean = np.mean(S_use, axis=0) + 1e-9
            flatness = gmean / amean

            contrast = librosa.feature.spectral_contrast(y=y_lp, sr=target_sr, fmin=125.0, n_bands=4)
            mfccs = librosa.feature.mfcc(y=y_lp, sr=target_sr, n_mfcc=13, fmax=lowpass_hz)
            n_frames = mfccs.shape[1]
            delta_w = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
            dmfccs = librosa.feature.delta(mfccs, width=delta_w) if delta_w >= 3 else np.zeros_like(mfccs)

            rms_mean = float(np.mean(rms_db_frames))
            fdict = {
                "rms_db_mean": rms_mean,
                "rms_db_std": float(np.std(rms_db_frames)),
                "silence_ratio": float(np.mean(rms < 0.005)),
                "zcr_mean": float(np.mean(zcr)),
                "zcr_std": float(np.std(zcr)),
                "spec_centroid_mean": float(np.mean(centroid)),
                "spec_centroid_std": float(np.std(centroid)),
                "spec_bw_mean": float(np.mean(bandwidth)),
                "spec_bw_std": float(np.std(bandwidth)),
                "spec_rolloff_mean": float(np.mean(rolloff)),
                "spec_flatness_mean": float(np.mean(flatness)),
                "spec_flatness_std": float(np.std(flatness)),
            }
            for b in range(contrast.shape[0]):
                fdict[f"spec_contrast_b{b}_mean"] = float(np.mean(contrast[b]))
            for i in range(13):
                fdict[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
                fdict[f"mfcc_{i+1}_std"] = float(np.std(mfccs[i]))
                fdict[f"mfcc_{i+1}_p10"] = float(np.percentile(mfccs[i], 10))
                fdict[f"mfcc_{i+1}_p90"] = float(np.percentile(mfccs[i], 90))
                fdict[f"dmfcc_{i+1}_mean"] = float(np.mean(dmfccs[i]))
                fdict[f"dmfcc_{i+1}_std"] = float(np.std(dmfccs[i]))

            x_vec = np.array([[fdict.get(c, 0.0) for c in feat_cols]], dtype=np.float32)
            probs = pipe.predict_proba(x_vec)[0]
            pred_cls = str(le.classes_[int(np.argmax(probs))])
            conf = float(np.max(probs))
            if pred_cls == "traffic":
                sym = "A_TRAFFIC_HIGH" if rms_mean >= traffic_high_db else "A_TRAFFIC_MOD"
            elif pred_cls == "construction_industry":
                sym = "A_CONSTRUCTION"
            else:
                sym = "A_AMBIENT"
            return sym, pred_cls, conf, rms_mean

        events: List[AcousticEvent] = []
        cursor = 0.0
        win_samples = max(2048, int(round(window_sec * target_sr)))
        for ap in audio_paths:
            y = _decode_audio(Path(ap))
            if y is None or len(y) < 1024:
                continue
            if len(y) <= int(1.5 * win_samples):
                sym, pred_cls, conf, rms_mean = _classify_segment(y)
                dur = max(window_sec, len(y) / float(target_sr))
                events.append(AcousticEvent(cursor, cursor + dur, sym, pred_cls, conf, rms_mean))
                cursor += dur
            else:
                # Slice continuous audio / video track into window_sec blocks
                for start_s in range(0, len(y), win_samples):
                    chunk = y[start_s : start_s + win_samples]
                    if len(chunk) < 1024:
                        break
                    sym, pred_cls, conf, rms_mean = _classify_segment(chunk)
                    dur = len(chunk) / float(target_sr)
                    events.append(AcousticEvent(cursor, cursor + dur, sym, pred_cls, conf, rms_mean))
                    cursor += dur
        return cls(events)


class MultimodalSymbolizer:
    """
    Converts a candidate tracklet stitch pair (t_pre -> t_post) plus scene context
    and aligned Dhaka acoustic events into a discrete terminal token sequence for the PCFG.

    Terminal sequence layout (length 8):
      [pre_motion, gap_dur, occ_type, acoustic_ctx, kin_fit, dir_fit, scale_fit, cls_fit]
    """

    def __init__(
        self,
        fps: float = 10.0,
        static_occluder_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
        img_width: int = 1920,
        img_height: int = 1080,
    ):
        self.fps = fps
        # Optional static occluder rectangles (x, y, w, h), e.g., ch093 center metal pole
        self.static_occluder_boxes = list(static_occluder_boxes or [])
        self.img_width = img_width
        self.img_height = img_height

    def _speed_token(self, speed_px_per_frame: float, box_diag: float) -> str:
        # Normalize speed by object diagonal & fps so it generalizes across 10 FPS / 25 FPS and camera zoom
        norm_speed_sec = (speed_px_per_frame * self.fps) / max(box_diag, 25.0)
        if norm_speed_sec < 0.15:
            return "M_STOP"
        if norm_speed_sec < 0.85:
            return "M_SLOW"
        if norm_speed_sec < 2.20:
            return "M_MED"
        return "M_FAST"

    def _gap_token(self, gap_frames: int) -> str:
        gap_sec = gap_frames / max(self.fps, 1e-6)
        if gap_sec <= 0.8:
            return "G_SHORT"
        if gap_sec <= 3.0:
            return "G_MED"
        return "G_LONG"

    def _near_static_occluder(self, box: Detection, margin: float = 45.0) -> bool:
        for ox, oy, ow, oh in self.static_occluder_boxes:
            occ_det = Detection(box.frame, -1, ox - margin, oy - margin, ow + 2 * margin, oh + 2 * margin)
            if bbox_iou(box, occ_det) > 0.0:
                return True
        return False

    def _classify_occlusion_cause(
        self,
        pre: Tracklet,
        post: Tracklet,
        all_detections_by_frame: Optional[Dict[int, List[Detection]]] = None,
    ) -> str:
        tail = pre.tail_box()
        head = post.head_box()
        if self._near_static_occluder(tail) or self._near_static_occluder(head):
            return "OCC_POLE"

        # Check if another larger/overlapping vehicle crossed tail or head within +/- 2 frames
        if all_detections_by_frame:
            for ref_box in (tail, head):
                for df in (-1, 0, 1):
                    for other in all_detections_by_frame.get(ref_box.frame + df, []):
                        if other.track_id in (pre.track_id, post.track_id):
                            continue
                        if bbox_iou(ref_box, other) >= 0.15:
                            return "OCC_VEHICLE"

        # Slow / stopped disappearance typically indicates traffic queue/congestion dropout
        tail_diag = math.hypot(tail.w, tail.h)
        if self._speed_token(pre.tail_speed(), tail_diag) in ("M_STOP", "M_SLOW"):
            return "OCC_CONGESTION"
        return "OCC_DET_DROP"

    def symbolize_pair(
        self,
        pre: Tracklet,
        post: Tracklet,
        audio_timeline: Optional[AudioTimeline] = None,
        all_detections_by_frame: Optional[Dict[int, List[Detection]]] = None,
        use_audio: bool = True,
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        Produce the 8-token multimodal terminal string and continuous kinematic diagnostics
        for candidate stitch (pre -> post).
        """
        gap_frames = post.start_frame - pre.end_frame
        tail = pre.tail_box()
        head = post.head_box()
        tail_diag = max(math.hypot(tail.w, tail.h), 25.0)
        head_diag = max(math.hypot(head.w, head.h), 25.0)
        mean_diag = 0.5 * (tail_diag + head_diag)

        vx1, vy1 = pre.tail_velocity(k=5)
        vx2, vy2 = post.head_velocity(k=5)
        sp1 = math.hypot(vx1, vy1)
        sp2 = math.hypot(vx2, vy2)

        # Predict constant-velocity & damped-velocity (for congestion) positions
        pred_cx_cv = tail.cx + vx1 * gap_frames
        pred_cy_cv = tail.cy + vy1 * gap_frames
        # Damped prediction accounts for slowing behind an occluder/queue
        pred_cx_damp = tail.cx + 0.5 * vx1 * gap_frames
        pred_cy_damp = tail.cy + 0.5 * vy1 * gap_frames

        err_cv = math.hypot(head.cx - pred_cx_cv, head.cy - pred_cy_cv)
        err_damp = math.hypot(head.cx - pred_cx_damp, head.cy - pred_cy_damp)
        raw_dist = math.hypot(head.cx - tail.cx, head.cy - tail.cy)

        # Normalized prediction residual (relative to object size + gap uncertainty)
        allowed_scale = mean_diag * (0.9 + 0.22 * (gap_frames / max(self.fps, 1.0)))
        best_err = min(err_cv, err_damp)
        norm_err = best_err / max(allowed_scale, 20.0)

        # Check forward motion consistency (did the object actually move in its heading direction?)
        disp_x = head.cx - tail.cx
        disp_y = head.cy - tail.cy
        disp_norm = math.hypot(disp_x, disp_y)

        if sp1 < 0.8 and sp2 < 0.8:
            # Stationary / queued vehicle: tiny displacement is aligned, huge jump is opposite
            dir_tok = "D_ALIGNED" if raw_dist <= 1.2 * mean_diag else "D_OPPOSITE"
            cos_sim = 1.0 if raw_dist <= 1.2 * mean_diag else -1.0
        elif disp_norm < 0.25 * mean_diag:
            dir_tok = "D_ALIGNED"
            cos_sim = 0.85
        else:
            # Compare exit velocity (if moving) and entry velocity (if moving) against gap displacement vector
            sims = []
            if sp1 >= 0.8:
                sims.append((vx1 * disp_x + vy1 * disp_y) / (sp1 * disp_norm + 1e-8))
            if sp2 >= 0.8:
                sims.append((vx2 * disp_x + vy2 * disp_y) / (sp2 * disp_norm + 1e-8))
            cos_sim = sum(sims) / len(sims) if sims else 0.5
            if cos_sim >= 0.55:
                dir_tok = "D_ALIGNED"
            elif cos_sim >= 0.0:
                dir_tok = "D_TURN"
            else:
                dir_tok = "D_OPPOSITE"

        # Kinematic residual token (calibrated to preserve tight vs. ambiguous CCTV occlusion separation)
        if norm_err <= 0.38:
            kin_tok = "K_TIGHT"
        elif norm_err <= 0.78:
            kin_tok = "K_MODERATE"
        elif norm_err <= 1.40:
            kin_tok = "K_LOOSE"
        else:
            kin_tok = "K_IMPLAUSIBLE"

        # Bounding-box scale/aspect consistency (helps reject cross-scale false stitches)
        area_ratio = max(tail.area, 1.0) / max(head.area, 1.0)
        area_ratio = max(area_ratio, 1.0 / area_ratio)
        ar1 = tail.w / max(tail.h, 1.0)
        ar2 = head.w / max(head.h, 1.0)
        ar_ratio = max(ar1 / max(ar2, 0.1), ar2 / max(ar1, 0.1))
        if area_ratio <= 1.65 and ar_ratio <= 1.45:
            scale_tok = "S_MATCH"
        elif area_ratio <= 2.60 and ar_ratio <= 1.90:
            scale_tok = "S_SHIFT"
        else:
            scale_tok = "S_MISMATCH"

        pre_motion = self._speed_token(sp1, tail_diag)
        gap_tok = self._gap_token(gap_frames)
        occ_tok = self._classify_occlusion_cause(pre, post, all_detections_by_frame)
        cls_tok = class_compatibility(pre.dominant_class_name, post.dominant_class_name)

        if use_audio and audio_timeline is not None:
            audio_tok, audio_conf = audio_timeline.symbol_for_frame_range(pre.end_frame, post.start_frame, self.fps)
        else:
            audio_tok, audio_conf = "A_NEUTRAL", 1.0

        tokens = [pre_motion, gap_tok, occ_tok, audio_tok, kin_tok, dir_tok, scale_tok, cls_tok]
        diag = {
            "gap_frames": float(gap_frames),
            "gap_sec": round(gap_frames / max(self.fps, 1e-6), 3),
            "norm_err": round(norm_err, 4),
            "err_cv_px": round(err_cv, 2),
            "err_damp_px": round(err_damp, 2),
            "raw_dist_px": round(raw_dist, 2),
            "cos_sim": round(cos_sim, 4),
            "area_ratio": round(area_ratio, 3),
            "audio_conf": round(audio_conf, 3),
        }
        return tokens, diag
