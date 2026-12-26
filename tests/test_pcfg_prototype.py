"""
End-to-End Verification & Synthetic Dhaka CCTV Occlusion Benchmark for the
Multimodal PCFG Tracklet-Stitching Prototype (runs with Python stdlib — zero GPU needed).

Validates:
  1. Center-pole occlusion recovery (EP_TRANSIT)
  2. Congested Dhaka stop-go occlusion aided by loud traffic audio (A_TRAFFIC_HIGH -> EP_CONGESTED)
  3. Same-class "Multi-Impersonation" resolution via Hungarian bipartite optimization
     (two identical Rickshaws crossing behind an occluder without swapping IDs)
  4. Cross-class EDA confusion recovery (Car -> MPV behind occlusion via C_CONFUSABLE)
  5. False-link rejection (opposite-direction / distant unrelated detections)
  6. CVAT MOT 1.1 .zip export/import integrity + vector SVG parse tree rendering
  7. Full HOTA / AssA / IDF1 / MOTA / IDSW benchmark across all 7 methods
"""

from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prototype.baselines import HMMStitcher, KalmanStitcher, MarkovStitcher, NGramStitcher
from prototype.mot_io import (
    DHAKA_17_CLASSES,
    Detection,
    export_cvat_mot11_zip,
    read_mot_txt,
    write_mot_txt,
)
from prototype.mot_metrics import compare_trackers_table, evaluate_mot
from prototype.pcfg_stitcher import (
    MultimodalPCFGStitcher,
    render_parse_tree_ascii,
    render_parse_tree_svg,
)
from prototype.symbolizer import AcousticEvent, AudioTimeline


def build_synthetic_dhaka_occlusion_benchmark() -> Tuple[List[Detection], List[Detection], AudioTimeline, List[Tuple[float, float, float, float]]]:
    """
    Construct a deterministic 10 FPS (120 frames = 12s) Dhaka intersection scenario
    with realistic occlusion challenges matching our EDA findings:
      - GT 1 (Bus):        steady transit behind ch093 center pole (frames 25-39 occluded)
      - GT 2 (Car -> MPV): class flicker behind occlusion (frames 32-44), tests C_CONFUSABLE
      - GT 3 & GT 4 (Two identical Rickshaws, adjacent lanes): simultaneous crossing behind pole
        (frames 50-62), tests same-class MULTI-IMPERSONATION resolution
      - GT 5 (CNG):        congested slow stop-go behind a bus during loud Dhaka traffic jam
        (frames 68-100, 3.2s gap + mild drift), tests Multimodal Audio (A_TRAFFIC_HIGH) advantage
      - GT 6 (Truck):      opposite-direction decoy passing near pole (should NOT falsely stitch)
    """
    gt: List[Detection] = []
    raw: List[Detection] = []
    cls_idx = {name: i + 1 for i, name in enumerate(DHAKA_17_CLASSES)}
    pole_box = (920.0, 0.0, 90.0, 1080.0)

    def add_obs(f: int, gt_id: int, raw_id: int | None, x: float, y: float, w: float, h: float, cname: str, raw_cname: str | None = None):
        gt.append(Detection(f, gt_id, x, y, w, h, 1.0, cls_idx[cname], 1.0))
        if raw_id is not None:
            rc = raw_cname or cname
            raw.append(Detection(f, raw_id, x, y, w, h, 0.92, cls_idx[rc], 1.0))

    for f in range(1, 121):
        # 1. Bus crossing center pole (frames 1..70, occluded 26..39 -> raw IDs 101 -> 201)
        if 1 <= f <= 70:
            x = 520.0 + 16.0 * f
            rid = 101 if f <= 25 else (201 if f >= 40 else None)
            add_obs(f, 1, rid, x, 380.0, 180.0, 95.0, "Bus")

        # 2. Car with EDA Car<->MPV label flicker across occlusion (frames 10..80, occluded 33..44 -> raw IDs 102 -> 202)
        if 10 <= f <= 80:
            x = 580.0 + 12.0 * (f - 10)
            if f <= 32:
                add_obs(f, 2, 102, x, 540.0, 110.0, 62.0, "Car", "Car")
            elif f >= 45:
                add_obs(f, 2, 202, x, 540.0, 112.0, 64.0, "Car", "MPV")
            else:
                add_obs(f, 2, None, x, 540.0, 110.0, 62.0, "Car")

        # 3 & 4. Multi-Impersonation: Two identical Rickshaws in parallel lanes behind pole (occluded 51..62)
        if 20 <= f <= 95:
            x3 = 640.0 + 10.5 * (f - 20)
            rid3 = 103 if f <= 50 else (203 if f >= 63 else None)
            add_obs(f, 3, rid3, x3, 660.0, 74.0, 58.0, "Rickshaw")

            x4 = 655.0 + 10.0 * (f - 20)
            rid4 = 104 if f <= 50 else (204 if f >= 63 else None)
            add_obs(f, 4, rid4, x4, 755.0, 72.0, 56.0, "Rickshaw")

        # 5. Congested Dhaka CNG stuck behind jam (long 3.2s gap frames 69..100 + slight slowing/turn)
        if 40 <= f <= 120:
            if f <= 68:
                x5 = 400.0 + 3.8 * (f - 40)
                y5 = 840.0
                add_obs(f, 5, 105, x5, y5, 86.0, 58.0, "CNG")
            elif f >= 101:
                # Slowed down & slightly shifted during traffic jam (damped kinematics)
                x5 = 400.0 + 3.8 * 28 + 1.6 * (f - 68)
                y5 = 865.0 + 0.4 * (f - 101)
                add_obs(f, 5, 205, x5, y5, 88.0, 60.0, "CNG")
            else:
                x5 = 400.0 + 3.8 * 28 + 1.6 * (f - 68)
                y5 = 840.0 + 25.0 * ((f - 68) / 33.0)
                add_obs(f, 5, None, x5, y5, 86.0, 58.0, "CNG")

        # 6. Opposite-direction Truck decoy (frames 20..85, moving right-to-left)
        if 20 <= f <= 85:
            x6 = 1600.0 - 14.0 * (f - 20)
            add_obs(f, 6, 106, x6, 230.0, 170.0, 90.0, "Truck")

    # Aligned Dhaka acoustic timeline: steady moderate traffic early, loud horn jam during frames 65-115
    audio_tl = AudioTimeline([
        AcousticEvent(0.0, 6.2, "A_TRAFFIC_MOD", "traffic", 0.91, -23.4),
        AcousticEvent(6.2, 12.5, "A_TRAFFIC_HIGH", "traffic", 0.97, -16.8),
    ])
    return gt, raw, audio_tl, [pole_box]


def run_all_tests() -> None:
    gt, raw, audio_tl, occluders = build_synthetic_dhaka_occlusion_benchmark()

    # 1. Test MOT 1.1 I/O & CVAT zip round-trip
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        mot_p = write_mot_txt(raw, tmp_dir / "raw.txt")
        reloaded = read_mot_txt(mot_p)
        assert len(reloaded) == len(raw), f"MOT round-trip mismatch: {len(reloaded)} vs {len(raw)}"

        zpath = export_cvat_mot11_zip(raw, tmp_dir / "test_cvat.zip", seq_name="dhaka_synth", fps=10.0, seq_length=120)
        with zipfile.ZipFile(zpath, "r") as zf:
            names = set(zf.namelist())
            assert {"gt/gt.txt", "gt/labels.txt", "seqinfo.ini"} <= names, f"Missing CVAT MOT 1.1 entries: {names}"
            lbl_lines = zf.read("gt/labels.txt").decode("utf-8").strip().splitlines()
            assert len(lbl_lines) == 17 and lbl_lines[12] == "Rickshaw"
        print("[PASS] MOT 1.1 read/write & CVAT 1.1 zip validation")

        # 2. Run all 7 methods
        mm_pcfg = MultimodalPCFGStitcher(fps=10.0, use_audio=True, static_occluder_boxes=occluders)
        vis_pcfg = MultimodalPCFGStitcher(fps=10.0, use_audio=False, static_occluder_boxes=occluders)
        kalman = KalmanStitcher(fps=10.0)
        markov = MarkovStitcher(fps=10.0)
        ngram = NGramStitcher(fps=10.0)
        hmm = HMMStitcher(fps=10.0)

        mm_dets, mm_acc, mm_map = mm_pcfg.stitch(raw, audio_timeline=audio_tl, interpolate_gaps=False)
        vis_dets, vis_acc, _ = vis_pcfg.stitch(raw, audio_timeline=None, interpolate_gaps=False)
        kal_dets, _, _ = kalman.stitch(raw, interpolate_gaps=False)
        mkv_dets, _, _ = markov.stitch(raw, interpolate_gaps=False)
        ngr_dets, _, _ = ngram.stitch(raw, interpolate_gaps=False)
        hmm_dets, _, _ = hmm.stitch(raw, interpolate_gaps=False)

        # Verify specific challenging Dhaka stitches in Multimodal PCFG
        stitched_pairs = {(c.pre_id, c.post_id): c for c in mm_acc}
        assert (101, 201) in stitched_pairs, "Failed to stitch Bus across center pole"
        assert (102, 202) in stitched_pairs, "Failed to stitch Car->MPV EDA confusable pair"
        assert (103, 203) in stitched_pairs and (104, 204) in stitched_pairs, "Failed same-class multi-impersonation Rickshaw resolution!"
        assert (103, 204) not in stitched_pairs and (104, 203) not in stitched_pairs, "Swapped same-class Rickshaws!"
        assert (105, 205) in stitched_pairs, "Failed congested Dhaka CNG stitch under A_TRAFFIC_HIGH"
        assert all(c.pre_id != 106 and c.post_id != 106 for c in mm_acc), "Falsely stitched opposite-direction Truck decoy!"
        print(f"[PASS] Multimodal PCFG resolved all {len(mm_acc)} true occlusions with 0 false links and 0 impersonation swaps!")

        # 3. Verify Parse Tree ASCII & Vector SVG rendering
        svg_str = render_parse_tree_svg(stitched_pairs[(105, 205)], tmp_dir / "cng_tree.svg")
        assert "<svg" in svg_str and "A_TRAFFIC_HIGH" in svg_str and "EP_CONGESTED" in svg_str
        ascii_tree = render_parse_tree_ascii(stitched_pairs[(105, 205)].parse_tree)
        assert "TRACK_STITCH" in ascii_tree
        print("[PASS] CKY Parse Tree ASCII & SVG XAI generation verified")
        print("\nSample CKY Derivation Tree (Congested CNG under A_TRAFFIC_HIGH):\n" + ascii_tree)

        # 4. Evaluate HOTA / AssA / IDF1 / MOTA / IDSW across all 7 methods
        results: Dict[str, Dict[str, float]] = {
            "Raw ByteTrack (Unstitched)": evaluate_mot(gt, raw),
            "Kalman Extrapolation": evaluate_mot(gt, kal_dets),
            "1st-Order Markov": evaluate_mot(gt, mkv_dets),
            "Trigram (N-Gram)": evaluate_mot(gt, ngr_dets),
            "3-State HMM (Viterbi)": evaluate_mot(gt, hmm_dets),
            "Visual-Only PCFG (Ablation)": evaluate_mot(gt, vis_dets),
            "Multimodal PCFG (Ours)": evaluate_mot(gt, mm_dets),
        }
        print("\n=== Synthetic Dhaka Occlusion & Multi-Impersonation Benchmark ===")
        print(compare_trackers_table(results))

        assert results["Multimodal PCFG (Ours)"]["IDSW"] == 0, f"Expected 0 IDSW, got {results['Multimodal PCFG (Ours)']['IDSW']}"
        assert results["Multimodal PCFG (Ours)"]["IDF1"] > results["Raw ByteTrack (Unstitched)"]["IDF1"]
        assert results["Multimodal PCFG (Ours)"]["IDF1"] > results["Kalman Extrapolation"]["IDF1"]
        assert results["Multimodal PCFG (Ours)"]["HOTA"] >= results["Visual-Only PCFG (Ablation)"]["HOTA"]
        print("\n[ALL TESTS PASSED] Prototype engine, baselines, CVAT exporter, and MOT metrics verified cleanly.")


if __name__ == "__main__":
    run_all_tests()
