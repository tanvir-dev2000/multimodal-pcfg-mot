"""Unit & integration tests for the unified CSE713 full pipeline and calibrated PCFG serialization."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline import MultimodalTrackingPipeline, PipelineConfig
from prototype.pcfg_stitcher import MultimodalPCFGStitcher


def test_calibrated_pcfg_artifacts_exist_and_roundtrip() -> None:
    mm_path = ROOT_DIR / "models" / "pcfg" / "dhaka_multimodal_pcfg.json"
    vo_path = ROOT_DIR / "models" / "pcfg" / "dhaka_visual_only_pcfg.json"
    assert mm_path.exists(), f"Missing {mm_path}"
    assert vo_path.exists(), f"Missing {vo_path}"

    mm = MultimodalPCFGStitcher.load_json(mm_path)
    vo = MultimodalPCFGStitcher.load_json(vo_path)
    assert mm.use_audio is True
    assert vo.use_audio is False
    assert mm.llr_threshold > 0
    assert vo.llr_threshold > 0
    print("[PASS] Calibrated Multimodal & Visual-Only PCFG JSON artifacts load cleanly.")


def test_pipeline_end_to_end_on_pretracked_dhaka_sequence() -> None:
    raw_mot = ROOT_DIR / "prototype_outputs" / "cvat_drafts" / "ch093_win5_666s" / "ch093_win5_666s_bytetrack_raw.txt"
    gt_mot = ROOT_DIR / "prototype_outputs" / "cvat_verified_gt" / "ch093_win5_666s" / "gt.txt"
    if not raw_mot.exists() or not gt_mot.exists():
        print("[SKIP] Local ch093_win5_666s raw/gt MOT files not present.")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        # Test graceful fallback when no audio is supplied (Visual-Only Fallback)
        cfg = PipelineConfig(
            raw_mot_path=raw_mot,
            gt_mot_path=gt_mot,
            out_dir=Path(tmpdir),
            seq_name="ch093_win5_test",
            camera_preset="ch093",
            use_audio=True,           # No audio file supplied -> must cleanly fall back, never crash
            render_video=False,
            export_cvat_zip=True,
            run_baselines=True,
        )
        res = MultimodalTrackingPipeline(cfg).run()
        assert res.mode_used == "visual_only_fallback", f"Expected fallback, got {res.mode_used}"
        assert res.stitches_accepted > 0
        assert Path(res.artifacts["stitched_mot_txt"]).exists()
        assert Path(res.artifacts["cvat_mot11_zip"]).exists()
        assert Path(res.artifacts["pipeline_report_json"]).exists()
        assert Path(res.artifacts["pipeline_summary_md"]).exists()
        assert len(res.artifacts["parse_tree_svgs"]) == res.stitches_accepted
        assert res.evaluation is not None
        raw_idsw = res.evaluation["raw_bytetrack"]["IDSW"]
        pcfg_idsw = res.evaluation["calibrated_pcfg"]["IDSW"]
        assert pcfg_idsw < raw_idsw, f"Expected IDSW drop: raw={raw_idsw}, pcfg={pcfg_idsw}"
        print(
            f"[PASS] Full pipeline pre-tracked integration + graceful fallback verified: "
            f"IDSW {raw_idsw} -> {pcfg_idsw}, HOTA {res.evaluation['raw_bytetrack']['HOTA']:.2f} -> "
            f"{res.evaluation['calibrated_pcfg']['HOTA']:.2f}, {res.stitches_accepted} SVG parse trees."
        )


if __name__ == "__main__":
    test_calibrated_pcfg_artifacts_exist_and_roundtrip()
    test_pipeline_end_to_end_on_pretracked_dhaka_sequence()
    print("[ALL PIPELINE TESTS PASSED]")
