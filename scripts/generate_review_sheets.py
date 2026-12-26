"""
Generate Visual Human-Verification Review Sheets (HTML + PNG Contact Sheet)
for broken tracklet occlusion pairs in DMP Dhaka CCTV footage.

Instead of scrubbing hundreds of frames in CVAT from scratch, this script highlights
only the top candidate broken tracklet pairs (pre-occlusion tail crop + post-occlusion
head crop + frame gap + class + PCFG LLR + acoustic context) so human ground-truth
verification takes ~3-5 minutes per clip.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prototype.mot_io import Detection, Tracklet, extract_tracklets, read_mot_txt
from prototype.pcfg_stitcher import MultimodalPCFGStitcher, StitchCandidate
from prototype.symbolizer import AcousticEvent, AudioTimeline


def _crop_box(frame, det: Detection, pad_frac: float = 0.35, out_size: Tuple[int, int] = (200, 140)):
    import cv2
    H, W = frame.shape[:2]
    pw = det.w * pad_frac
    ph = det.h * pad_frac
    x1 = max(0, int(det.x - pw))
    y1 = max(0, int(det.y - ph))
    x2 = min(W, int(det.x + det.w + pw))
    y2 = min(H, int(det.y + det.h + ph))
    crop = frame[y1:y2, x1:x2].copy()
    if crop.size == 0:
        crop = frame[:out_size[1], :out_size[0]].copy()
    # Draw tight green box inside crop showing exact target vehicle
    bx1, by1 = int(det.x) - x1, int(det.y) - y1
    bx2, by2 = int(det.x + det.w) - x1, int(det.y + det.h) - y1
    cv2.rectangle(crop, (bx1, by1), (bx2, by2), (16, 185, 129), 2)
    return cv2.resize(crop, out_size)


def _img_to_b64_jpg(img) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def generate_review_sheet(
    video_path: Path,
    raw_mot_path: Path,
    out_dir: Path,
    seq_name: str,
    fps: float = 10.0,
    max_pairs: int = 24,
    audio_timeline: AudioTimeline | None = None,
    pole_box: Tuple[float, float, float, float] | None = None,
) -> Dict[str, str]:
    import cv2
    import numpy as np

    raw_dets = read_mot_txt(raw_mot_path)
    tracklets = extract_tracklets(raw_dets, min_len=2)
    t_by_id: Dict[int, Tracklet] = {t.track_id: t for t in tracklets}
    by_frame: Dict[int, List[Detection]] = {}
    for d in raw_dets:
        by_frame.setdefault(d.frame, []).append(d)

    tl = audio_timeline or AudioTimeline([AcousticEvent(0.0, 600.0, "A_TRAFFIC_HIGH", "traffic", 0.92, -18.5)])
    occs = [pole_box] if pole_box else []
    stitcher = MultimodalPCFGStitcher(fps=fps, use_audio=True, static_occluder_boxes=occs)

    # Collect accepted PCFG pairs + borderline near-threshold pairs for unbiased human review
    _, accepted, _ = stitcher.stitch(raw_dets, audio_timeline=tl, interpolate_gaps=False)
    accepted_keys = {(c.pre_id, c.post_id) for c in accepted}

    candidates: List[Tuple[StitchCandidate, bool]] = [(c, True) for c in accepted]
    # Also include up to 6 borderline pairs (-0.5 <= LLR < threshold) so human reviewer can catch false negatives
    borderline: List[StitchCandidate] = []
    for i, pre in enumerate(tracklets):
        for j, post in enumerate(tracklets):
            if i == j or (pre.track_id, post.track_id) in accepted_keys:
                continue
            gap = post.start_frame - pre.end_frame
            if gap <= 0 or gap > stitcher.max_gap_frames:
                continue
            c = stitcher.score_pair(pre, post, audio_timeline=tl, detections_by_frame=by_frame)
            if -0.4 <= c.llr < stitcher.llr_threshold and c.tokens[-1] != "C_MISMATCH":
                borderline.append(c)
    borderline.sort(key=lambda c: c.llr, reverse=True)
    for c in borderline[: max(0, min(6, max_pairs - len(candidates)))]:
        candidates.append((c, False))
    candidates = candidates[:max_pairs]

    # Pre-fetch only the exact frames needed
    needed_frames = set()
    for c, _ in candidates:
        needed_frames.add(t_by_id[c.pre_id].tail_box().frame)
        needed_frames.add(t_by_id[c.post_id].head_box().frame)

    frame_cache: Dict[int, object] = {}
    cap = cv2.VideoCapture(str(video_path))
    f_idx = 0
    while needed_frames:
        ok, frame = cap.read()
        if not ok:
            break
        f_idx += 1
        if f_idx in needed_frames:
            frame_cache[f_idx] = frame
            needed_frames.discard(f_idx)
    cap.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    rows_html = []
    review_json = []
    tiles = []

    for idx, (c, is_acc) in enumerate(candidates, start=1):
        pre_box = t_by_id[c.pre_id].tail_box()
        post_box = t_by_id[c.post_id].head_box()
        f1 = frame_cache.get(pre_box.frame)
        f2 = frame_cache.get(post_box.frame)
        if f1 is None or f2 is None:
            continue
        crop1 = _crop_box(f1, pre_box)
        crop2 = _crop_box(f2, post_box)

        # Build compact PNG tile (pre + arrow strip + post + caption footer)
        arrow = np.full((140, 44, 3), 245, dtype=np.uint8)
        cv2.arrowedLine(arrow, (6, 70), (38, 70), (29, 78, 216), 3, tipLength=0.35)
        pair_img = np.hstack([crop1, arrow, crop2])
        footer = np.full((46, pair_img.shape[1], 3), 248, dtype=np.uint8)
        tag = "PCFG ACCEPT" if is_acc else "BORDERLINE"
        tcol = (4, 120, 87) if is_acc else (180, 83, 9)
        cv2.putText(
            footer,
            f"#{idx} ID {c.pre_id}({c.pre_class})->ID {c.post_id}({c.post_class}) gap={c.gap_sec:.1f}s",
            (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 23, 42), 1, cv2.LINE_AA,
        )
        cv2.putText(
            footer,
            f"{tag} | LLR={c.llr:+.2f} | {c.regime} | {c.tokens[3]}",
            (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, tcol, 1, cv2.LINE_AA,
        )
        tile = np.vstack([pair_img, footer])
        cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), (203, 213, 225), 1)
        tiles.append(tile)

        b1 = _img_to_b64_jpg(crop1)
        b2 = _img_to_b64_jpg(crop2)
        badge_cls = "acc" if is_acc else "bor"
        imp_note = " [Same-Class Multi-Impersonation Risk]" if c.is_same_class_impersonation_risk else ""
        rows_html.append(
            f"""
            <div class="card" data-pair="{c.pre_id}_{c.post_id}">
              <div class="hdr">
                <span><strong>#{idx}</strong> Track {c.pre_id} ({html.escape(c.pre_class)}, f={pre_box.frame}) &rarr; Track {c.post_id} ({html.escape(c.post_class)}, f={post_box.frame}) | Gap: {c.gap_sec:.1f}s{html.escape(imp_note)}</span>
                <span class="badge {badge_cls}">{tag} (LLR {c.llr:+.2f}, {html.escape(c.regime)})</span>
              </div>
              <div class="crops">
                <img src="data:image/jpeg;base64,{b1}" alt="pre"/>
                <div class="arrow">&rarr;</div>
                <img src="data:image/jpeg;base64,{b2}" alt="post"/>
                <div class="meta">
                  <div><b>Tokens:</b> <code>{' '.join(c.tokens)}</code></div>
                  <div><b>Acoustic Context:</b> {html.escape(c.tokens[3])}</div>
                  <label><input type="checkbox" {'checked' if is_acc else ''} class="verdict" data-pre="{c.pre_id}" data-post="{c.post_id}"/> Verified Same Vehicle</label>
                </div>
              </div>
            </div>
            """
        )
        review_json.append({
            "pair_index": idx, "pre_id": c.pre_id, "post_id": c.post_id,
            "pre_frame": pre_box.frame, "post_frame": post_box.frame,
            "pre_class": c.pre_class, "post_class": c.post_class,
            "gap_sec": c.gap_sec, "pcfg_accepted": is_acc,
            "llr": c.llr, "regime": c.regime, "tokens": c.tokens,
            "human_verified_same": None,
        })

    # Save PNG Contact Sheet (2 columns)
    sheet_png = out_dir / f"{seq_name}_review_sheet.png"
    if tiles:
        cols = 2
        if len(tiles) % cols != 0:
            tiles.append(np.full_like(tiles[0], 255))
        grid_rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
        sheet_img = np.vstack(grid_rows)
        cv2.imwrite(str(sheet_png), sheet_img)
    else:
        blank = np.full((120, 600, 3), 255, dtype=np.uint8)
        cv2.putText(blank, f"No candidate occlusion pairs found in {seq_name}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 41, 59), 2)
        cv2.imwrite(str(sheet_png), blank)

    # Save Interactive HTML Review Sheet (can export verified JSON in 1 click!)
    sheet_html = out_dir / f"{seq_name}_review_sheet.html"
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>CVAT Human Review Sheet - {html.escape(seq_name)}</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; background:#f8fafc; color:#0f172a; margin:20px; }}
  .card {{ background:#fff; border:1px solid #cbd5e1; border-radius:8px; padding:12px; margin-bottom:12px; }}
  .hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; font-size:14px; }}
  .crops {{ display:flex; align-items:center; gap:12px; flex-wrap:wrap; }}
  .crops img {{ border:1px solid #94a3b8; border-radius:4px; }}
  .arrow {{ font-size:26px; font-weight:bold; color:#1d4ed8; }}
  .meta {{ font-size:13px; line-height:1.6; }}
  .badge {{ padding:3px 8px; border-radius:12px; font-size:12px; font-weight:600; }}
  .acc {{ background:#d1fae5; color:#065f46; }}
  .bor {{ background:#fef3c7; color:#92400e; }}
  button {{ background:#1d4ed8; color:#fff; border:none; padding:10px 16px; border-radius:6px; cursor:pointer; font-size:14px; }}
</style></head><body>
<h2>Human Tracklet-Merge Verification Sheet: {html.escape(seq_name)}</h2>
<p>Review each pre-occlusion and post-occlusion crop pair below, check/uncheck <b>Verified Same Vehicle</b>, then click <b>Export Verified Merges JSON</b>.</p>
<button onclick="exportVerified()">Export Verified Merges JSON</button>
<hr/>
{''.join(rows_html) if rows_html else '<p>No candidate pairs found.</p>'}
<script>
function exportVerified() {{
  const out = [];
  document.querySelectorAll('.verdict').forEach(cb => {{
    out.push({{ pre_id: parseInt(cb.dataset.pre), post_id: parseInt(cb.dataset.post), same_vehicle: cb.checked }});
  }});
  const blob = new Blob([JSON.stringify({{ sequence: "{html.escape(seq_name)}", pairs: out }}, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = "{html.escape(seq_name)}_verified_merges.json";
  a.click();
}}
</script></body></html>"""
    sheet_html.write_text(html_doc, encoding="utf-8")
    json_p = out_dir / f"{seq_name}_review_candidates.json"
    json_p.write_text(json.dumps(review_json, indent=2), encoding="utf-8")
    print(f"[REVIEW SHEET] {seq_name}: {len(candidates)} candidate pairs -> {sheet_png.name} & {sheet_html.name}")
    return {"png": str(sheet_png), "html": str(sheet_html), "json": str(json_p), "count": str(len(candidates))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate visual human-verification review sheets for CVAT tracklet merges.")
    parser.add_argument("--video", type=str, required=True, help="Path to 10 FPS trimmed clip .mp4")
    parser.add_argument("--raw-mot", type=str, required=True, help="Path to raw ByteTrack MOT 1.1 .txt")
    parser.add_argument("--out-dir", type=str, required=True, help="Output folder")
    parser.add_argument("--seq-name", type=str, default=None, help="Sequence name")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-pairs", type=int, default=24)
    parser.add_argument("--pole-box", type=str, default=None, help="Optional static occluder 'x,y,w,h'")
    args = parser.parse_args()

    vp = Path(args.video)
    pole = tuple(float(v) for v in args.pole_box.split(",")) if args.pole_box else None
    generate_review_sheet(
        video_path=vp,
        raw_mot_path=Path(args.raw_mot),
        out_dir=Path(args.out_dir),
        seq_name=args.seq_name or vp.stem,
        fps=args.fps,
        max_pairs=args.max_pairs,
        pole_box=pole,
    )


if __name__ == "__main__":
    main()
