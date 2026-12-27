"""
Train & Export the Calibrated Dhaka Multimodal (and Visual-Only) PCFG Models.

Fits the full-vocabulary Laplace-smoothed MLE grammar across all 4 human-verified
Dhaka DMP CCTV cameras (6 sequences, 9,870 boxes, 107 manually verified pairs)
and calibrates the LLR operating threshold using the exact same objective validated
in the 4-Fold Leave-One-Camera-Out Cross-Validation benchmark.

Outputs:
  - models/pcfg/dhaka_multimodal_pcfg.json
  - models/pcfg/dhaka_visual_only_pcfg.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prototype.pcfg_stitcher import MultimodalPCFGStitcher
from scripts.run_loco_cv_benchmark import (
    _tune_threshold,
    extract_training_pairs,
    load_sequences,
)


def main() -> None:
    drafts_dir = ROOT_DIR / "prototype_outputs" / "cvat_drafts"
    gt_dir = ROOT_DIR / "prototype_outputs" / "cvat_verified_gt"
    out_dir = ROOT_DIR / "models" / "pcfg"
    out_dir.mkdir(parents=True, exist_ok=True)

    seqs = load_sequences(drafts_dir, gt_dir)
    print(f"[EXPORT] Loaded {len(seqs)} human-verified Dhaka sequences across {len({s['camera'] for s in seqs})} cameras.")

    th_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for mode, use_audio, fname in [
        ("multimodal", True, "dhaka_multimodal_pcfg.json"),
        ("visual_only", False, "dhaka_visual_only_pcfg.json"),
    ]:
        pairs = extract_training_pairs(seqs, use_audio=use_audio, fps=10.0, max_gap_sec=5.0)
        n_pos = sum(1 for _, y in pairs if y)
        n_neg = len(pairs) - n_pos

        # Fit MLE grammar on all 4 verified cameras
        fitted = MultimodalPCFGStitcher(fps=10.0, max_gap_sec=5.0, use_audio=use_audio)
        fitted.fit_mle(pairs, alpha=0.5, blend=0.65)
        learned_grammar = fitted.grammar

        best_th = _tune_threshold(
            seqs,
            lambda th, s, g=learned_grammar, ua=use_audio: MultimodalPCFGStitcher(
                fps=10.0,
                max_gap_sec=5.0,
                llr_threshold=th,
                use_audio=ua,
                static_occluder_boxes=s["occluders"],
                grammar=g,
            ),
            th_grid,
        )
        fitted.llr_threshold = best_th

        meta = {
            "mode": mode,
            "trained_at_utc": timestamp,
            "training_cameras": sorted({s["camera"] for s in seqs}),
            "training_sequences": [s["sequence"] for s in seqs],
            "n_labeled_pairs": len(pairs),
            "n_positive_pairs": n_pos,
            "n_hard_negative_pairs": n_neg,
            "laplace_alpha": 0.5,
            "prior_mle_blend": 0.65,
            "calibrated_llr_threshold": best_th,
            "loco_cv_reference": {
                "multimodal_idf1": 94.97,
                "multimodal_hota": 96.28,
                "multimodal_stitch_f1": 47.4,
                "multimodal_idsw_reduction_pct": 46.9,
            },
        }
        out_path = fitted.save_json(out_dir / fname, metadata=meta)

        # Round-trip verification
        reloaded = MultimodalPCFGStitcher.load_json(out_path)
        assert abs(reloaded.llr_threshold - best_th) < 1e-9
        assert reloaded.use_audio == use_audio
        print(
            f"[EXPORT] Saved {out_path.relative_to(ROOT_DIR)} | "
            f"pairs={len(pairs)} (pos={n_pos}, hard_neg={n_neg}) | calibrated_llr={best_th}"
        )


if __name__ == "__main__":
    main()
