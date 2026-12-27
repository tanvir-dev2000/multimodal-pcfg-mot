"""
CSE713 End-to-End Multimodal PCFG CCTV Multi-Object Tracking Pipeline.

Unifies:
  1. Stage 1 — Dhaka 17-class YOLO26s detector + ByteTrack initial tracklets
  2. Stage 2 — 4 kHz low-pass Dhaka acoustic context symbolizer (RandomForest)
  3. Stage 3 — Calibrated CNF PCFG tracklet stitcher (CKY Viterbi + Hungarian assignment)
  4. Stage 4 — Syntactic XAI vector SVG parse trees, MOT 1.1 exports, telemetry & demo video
"""

from .engine import MultimodalTrackingPipeline, PipelineConfig, PipelineResult

__all__ = [
    "MultimodalTrackingPipeline",
    "PipelineConfig",
    "PipelineResult",
]
