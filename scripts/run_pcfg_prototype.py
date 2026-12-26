"""
Run the End-to-End Multimodal PCFG Tracklet-Stitching Prototype & Baseline Benchmark.

Takes:
  - Raw ByteTrack MOT 1.1 predictions (`--raw-mot`)
  - Optional verified CVAT MOT 1.1 ground truth (`--gt-mot`) to compute HOTA / IDF1 / MOTA / IDSW
  - Optional Dhaka audio clips (`--audio-dir` + `--audio-model models/audio/dhaka_audio_symbolizer.joblib`)
  - Optional 10 FPS CCTV video (`--video`) to render a side-by-side Before vs. After demo MP4

Outputs:
  - Stitched MOT 1.1 file (`multimodal_pcfg_stitched.txt`)
  - Vector SVG PCFG Parse Trees for every stitched occlusion event (`parse_trees/*.svg`)
  - Markdown & CSV comparison across Raw, Kalman, Markov, N-Gram, HMM, Visual-Only PCFG, Multimodal PCFG
  - Side-by-side comparison demo video (`side_by_side_pcfg_demo.mp4`) if `--video` is provided
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prototype.baselines import HMMStitcher, KalmanStitcher, MarkovStitcher, NGramStitcher
from prototype.mot_io import Detection, read_mot_txt, write_mot_txt
from prototype.mot_metrics import compare_trackers_table, evaluate_mot
from prototype.pcfg_stitcher import (
    MultimodalPCFGStitcher,
    StitchCandidate,
    render_parse_tree_ascii,
    render_parse_tree_svg,
)
from prototype.symbolizer import AcousticEvent, AudioTimeline


def render_side_by_side_video(
    video_path: Path,
    raw_dets: List[Detection],
    stitched_dets: List[Detection],
    accepted: List[StitchCandidate],
    audio_timeline: AudioTimeline,
    out_mp4: Path,
    fps: float = 10.0,
) -> Path:
    """Render side-by-side video: Left = Raw ByteTrack, Right = Multimodal PCFG Stitcher."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Resize each half to 960x540 so combined 1920x540 plays smoothly everywhere
    half_w, half_h = 960, 540
    sx, sy = half_w / max(w, 1), half_h / max(h, 1)

    raw_by_f: Dict[int, List[Detection]] = {}
    for d in raw_dets:
        raw_by_f.setdefault(d.frame, []).append(d)
    st_by_f: Dict[int, List[Detection]] = {}
    for d in stitched_dets:
        st_by_f.setdefault(d.frame, []).append(d)

    stitched_root_ids = {c.pre_id for c in accepted}
    id_palette = [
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

        def draw_panel(img, dets: List[Detection], title: str, highlight_stitched: bool):
            cv2.rectangle(img, (0, 0), (half_w, 36), (15, 23, 42), -1)
            cv2.putText(img, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            for d in dets:
                x1, y1 = int(d.x * sx), int(d.y * sy)
                x2, y2 = int((d.x + d.w) * sx), int((d.y + d.h) * sy)
                col = id_palette[d.track_id % len(id_palette)]
                thick = 3 if (highlight_stitched and d.track_id in stitched_root_ids) else 2
                if d.visibility == 0.0:
                    # Dashed/cyan style for occluded interpolated frame
                    col = (6, 182, 212)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
                lbl = f"ID:{d.track_id} {d.class_name}"
                if d.visibility == 0.0:
                    lbl += " [OCC-STITCH]"
                cv2.putText(img, lbl, (x1, max(48, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        a_sym, a_conf = audio_timeline.symbol_at_time(f_idx / max(src_fps, 1e-6))
        draw_panel(left, raw_by_f.get(f_idx, []), f"BEFORE: Raw ByteTrack | Frame {f_idx}", False)
        draw_panel(
            right,
            st_by_f.get(f_idx, []),
            f"AFTER: Multimodal PCFG | Audio: {a_sym} ({a_conf:.2f}) | Stitches: {len(accepted)}",
            True,
        )
        combined = cv2.hconcat([left, right])
        writer.write(combined)

    cap.release()
    writer.release()
    print(f"[VIDEO] Saved side-by-side comparison demo: {out_mp4}")
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multimodal PCFG Tracklet-Stitching Prototype & Baselines.")
    parser.add_argument("--raw-mot", type=str, required=True, help="Raw tracker MOT 1.1 .txt file")
    parser.add_argument("--gt-mot", type=str, default=None, help="Optional verified CVAT MOT 1.1 gt.txt for HOTA/IDF1/IDSW")
    parser.add_argument("--video", type=str, default=None, help="Optional 10 FPS clip .mp4 for side-by-side visual demo")
    parser.add_argument("--audio-dir", type=str, default=None, help="Optional folder of Dhaka .m4a/.wav clips for real audio symbolizer")
    parser.add_argument("--audio-model", type=str, default="models/audio/dhaka_audio_symbolizer.joblib", help="Trained Dhaka audio joblib path")
    parser.add_argument("--fps", type=float, default=10.0, help="Frame rate of raw MOT sequence")
    parser.add_argument("--out-dir", type=str, default="prototype_outputs/pcfg_run", help="Output folder")
    parser.add_argument("--interpolate", action="store_true", help="Linearly interpolate occluded bounding boxes across stitched gaps")
    parser.add_argument("--pole-box", type=str, default=None, help="Optional static occluder box 'x,y,w,h' (e.g. ch093 center pole)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    trees_dir = out_dir / "parse_trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

    raw_dets = read_mot_txt(Path(args.raw_mot))
    print(f"[LOAD] Loaded {len(raw_dets):,} raw detections ({len({d.track_id for d in raw_dets})} unique IDs)")

    # Build audio timeline from trained Dhaka RandomForest model (or default moderate/high traffic stream)
    audio_model = Path(args.audio_model)
    if args.audio_dir and audio_model.exists():
        clips = sorted([p for p in Path(args.audio_dir).rglob("*") if p.suffix.lower() in {".m4a", ".wav", ".mp3"}])[:12]
        audio_tl = AudioTimeline.from_trained_symbolizer(clips, audio_model)
        print(f"[AUDIO] Symbolized {len(audio_tl.events)} Dhaka audio windows via {audio_model.name}")
    else:
        audio_tl = AudioTimeline([AcousticEvent(0.0, 600.0, "A_TRAFFIC_HIGH", "traffic", 0.92, -18.5)])
        print("[AUDIO] Using default Dhaka traffic acoustic context (pass --audio-dir for live audio decoding)")

    occluders: List[Tuple[float, float, float, float]] = []
    if args.pole_box:
        parts = [float(v.strip()) for v in args.pole_box.split(",")]
        if len(parts) == 4:
            occluders.append((parts[0], parts[1], parts[2], parts[3]))

    # Run Multimodal PCFG + Visual-Only PCFG + 4 Baselines
    mm_pcfg = MultimodalPCFGStitcher(fps=args.fps, use_audio=True, static_occluder_boxes=occluders)
    vis_pcfg = MultimodalPCFGStitcher(fps=args.fps, use_audio=False, static_occluder_boxes=occluders)
    kalman = KalmanStitcher(fps=args.fps)
    markov = MarkovStitcher(fps=args.fps)
    ngram = NGramStitcher(fps=args.fps)
    hmm = HMMStitcher(fps=args.fps)

    mm_dets, mm_accepted, _ = mm_pcfg.stitch(raw_dets, audio_timeline=audio_tl, interpolate_gaps=args.interpolate)
    vis_dets, vis_accepted, _ = vis_pcfg.stitch(raw_dets, audio_timeline=None, interpolate_gaps=args.interpolate)
    kal_dets, kal_n, _ = kalman.stitch(raw_dets, interpolate_gaps=args.interpolate)
    mkv_dets, mkv_n, _ = markov.stitch(raw_dets, interpolate_gaps=args.interpolate)
    ngr_dets, ngr_n, _ = ngram.stitch(raw_dets, interpolate_gaps=args.interpolate)
    hmm_dets, hmm_n, _ = hmm.stitch(raw_dets, interpolate_gaps=args.interpolate)

    write_mot_txt(mm_dets, out_dir / "multimodal_pcfg_stitched.txt")
    print(
        f"[STITCH COUNTS] Kalman={kal_n} | Markov={mkv_n} | N-Gram={ngr_n} | "
        f"HMM={hmm_n} | Visual-PCFG={len(vis_accepted)} | Multimodal-PCFG={len(mm_accepted)}"
    )

    # Export Syntactic XAI Parse Trees (SVG + JSON log)
    stitch_log = []
    for idx, cand in enumerate(mm_accepted, start=1):
        svg_p = trees_dir / f"parse_tree_{idx:02d}_t{cand.pre_id}_to_t{cand.post_id}.svg"
        render_parse_tree_svg(cand, svg_p)
        stitch_log.append({
            "pre_id": cand.pre_id, "post_id": cand.post_id,
            "pre_class": cand.pre_class, "post_class": cand.post_class,
            "gap_sec": cand.gap_sec, "regime": cand.regime,
            "llr": cand.llr, "tokens": cand.tokens,
            "multi_impersonation_risk": cand.is_same_class_impersonation_risk,
            "svg_file": svg_p.name,
        })
        if idx <= 3:
            print(f"\n--- Sample PCFG Parse Tree #{idx} (Track {cand.pre_id} -> {cand.post_id}, LLR=+{cand.llr}) ---")
            print(render_parse_tree_ascii(cand.parse_tree))

    (out_dir / "pcfg_stitch_decisions.json").write_text(json.dumps(stitch_log, indent=2), encoding="utf-8")

    # Formal MOT Evaluation if verified CVAT ground truth is supplied
    if args.gt_mot and Path(args.gt_mot).exists():
        gt_dets = read_mot_txt(Path(args.gt_mot))
        methods = {
            "Raw ByteTrack (Unstitched)": raw_dets,
            "Kalman Extrapolation": kal_dets,
            "1st-Order Markov": mkv_dets,
            "Trigram (N-Gram)": ngr_dets,
            "3-State HMM (Viterbi)": hmm_dets,
            "Visual-Only PCFG (Ablation)": vis_dets,
            "Multimodal PCFG (Ours)": mm_dets,
        }
        eval_res = {name: evaluate_mot(gt_dets, dets) for name, dets in methods.items()}
        md_table = compare_trackers_table(eval_res)
        print("\n=== Formal MOT Evaluation vs. CVAT Ground Truth ===\n" + md_table)
        (out_dir / "mot_benchmark_results.md").write_text("# MOT Tracking & Stitching Benchmark\n\n" + md_table + "\n", encoding="utf-8")
        (out_dir / "mot_benchmark_results.json").write_text(json.dumps(eval_res, indent=2), encoding="utf-8")

    if args.video and Path(args.video).exists():
        render_side_by_side_video(
            video_path=Path(args.video),
            raw_dets=raw_dets,
            stitched_dets=mm_dets,
            accepted=mm_accepted,
            audio_timeline=audio_tl,
            out_mp4=out_dir / "side_by_side_pcfg_demo.mp4",
            fps=args.fps,
        )


if __name__ == "__main__":
    main()
