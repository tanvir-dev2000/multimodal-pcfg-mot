"""
Zero-Shot External Unseen MOT Benchmark Validation on Official MOT17 (All 7 Training Sequences).

Proves cross-dataset, cross-camera, and cross-domain generalizability required by the project checklist:
  - Our PCFG stitcher (`models/pcfg/dhaka_visual_only_pcfg.json`) was trained SOLELY on 4 Dhaka
    Bangladesh vehicle CCTV cameras (`ch091`, `ch092`, `ch093`, `ch095`).
  - Zero retraining, zero rule editing, and zero threshold tuning are performed on MOT17.
  - Real public SDP detector outputs (`det/det.txt`) are tracked online with a deterministic
    ByteTrack-style two-stage IoU tracker (`max_age=3`), producing genuine occlusion fragments.
  - All 6 methods (Raw Base Tracker, Kalman, 1st-Order Markov, Trigram, 3-State HMM, Zero-Shot
    Dhaka PCFG) are scored against official MOT17 pedestrian ground truth (`gt/gt.txt`,
    `conf==1` & `class_id==1`) across all 7 unseen sequences (`MOT17-02` through `MOT17-13`).

Outputs saved to `external_mot17_outputs/` and `docs/External_MOT17_Validation_Summary.md`.
"""

from __future__ import annotations

import csv
import html
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prototype.baselines import HMMStitcher, KalmanStitcher, MarkovStitcher, NGramStitcher
from prototype.mot_io import Detection, bbox_iou
from prototype.mot_metrics import evaluate_mot
from prototype.pcfg_stitcher import MultimodalPCFGStitcher, hungarian_min_cost, render_parse_tree_svg
from scripts.run_loco_cv_benchmark import paired_ttest_and_wilcoxon


def _exact_wilcoxon_p(diffs: Sequence[float]) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value via sign-flip enumeration (exact for small n)."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    # Average ranks for ties of |d|
    abs_vals = sorted([(abs(d), i) for i, d in enumerate(nz)])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_vals[j + 1][0] - abs_vals[i][0]) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[abs_vals[k][1]] = avg_r
        i = j + 1
    w_pos = sum(r for d, r in zip(nz, ranks) if d > 0)
    w_tot = sum(ranks)
    w_obs = min(w_pos, w_tot - w_pos)
    extreme = 0
    total = 1 << n
    for mask in range(total):
        s = sum(ranks[b] for b in range(n) if (mask >> b) & 1)
        if min(s, w_tot - s) <= w_obs + 1e-9:
            extreme += 1
    return min(1.0, extreme / total)


def load_mot17_sequence(seq_dir: Path, target_fps: float = 10.0) -> Dict:
    """Load MOT17 sequence metadata, official pedestrian GT, and public SDP detections at ~target_fps."""
    info = dict(
        line.strip().split("=")
        for line in (seq_dir / "seqinfo.ini").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    src_fps = float(info["frameRate"])
    stride = max(1, int(round(src_fps / max(target_fps, 1.0))))
    eff_fps = src_fps / stride
    width = int(info["imWidth"])
    height = int(info["imHeight"])

    # Official MOT17 active pedestrian ground truth (flag == 1, class_id == 1)
    gt_dets: List[Detection] = []
    for raw in (seq_dir / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        p = raw.split(",")
        f_src = int(float(p[0]))
        if (f_src - 1) % stride != 0:
            continue
        flag = int(float(p[6]))
        cls_id = int(float(p[7]))
        vis = float(p[8]) if len(p) > 8 else 1.0
        if flag != 1 or cls_id != 1 or vis <= 0.0:
            continue
        f_new = (f_src - 1) // stride + 1
        gt_dets.append(
            Detection(
                frame=f_new,
                track_id=int(float(p[1])),
                x=float(p[2]),
                y=float(p[3]),
                w=max(1.0, float(p[4])),
                h=max(1.0, float(p[5])),
                conf=1.0,
                class_id=1,
                visibility=vis,
            )
        )

    # Public SDP detections (class_id = 1 for pedestrian, identical class across all objects -> severe multi-impersonation!)
    det_by_frame: Dict[int, List[Detection]] = defaultdict(list)
    for raw in (seq_dir / "det" / "det.txt").read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        p = raw.split(",")
        f_src = int(float(p[0]))
        if (f_src - 1) % stride != 0:
            continue
        conf = float(p[6])
        if conf < 0.20:
            continue
        w = float(p[4])
        h = float(p[5])
        if w < 4.0 or h < 8.0:
            continue
        f_new = (f_src - 1) // stride + 1
        det_by_frame[f_new].append(
            Detection(
                frame=f_new,
                track_id=-1,
                x=float(p[2]),
                y=float(p[3]),
                w=w,
                h=h,
                conf=conf,
                class_id=1,
                visibility=1.0,
            )
        )

    return {
        "name": seq_dir.name,
        "src_fps": src_fps,
        "eff_fps": eff_fps,
        "width": width,
        "height": height,
        "gt_dets": gt_dets,
        "det_by_frame": det_by_frame,
    }


def run_online_bytetrack_style_iou(
    det_by_frame: Dict[int, List[Detection]],
    high_conf: float = 0.45,
    low_conf: float = 0.25,
    iou_thresh: float = 0.30,
    max_age: int = 3,
) -> List[Detection]:
    """
    Deterministic ByteTrack-style two-stage online IoU tracker on public MOT17 detections.
    Uses a short online buffer (`max_age=3`) typical of real-time CCTV association so real
    occlusions produce genuine tracklet fragmentation for downstream stitching methods.
    """
    all_frames = sorted(det_by_frame.keys())
    active: Dict[int, Dict] = {}  # tid -> {box, vx, vy, last_frame}
    next_tid = 1
    out: List[Detection] = []

    def _predict_box(st: Dict, f: int) -> Detection:
        dt = f - st["last_frame"]
        b = st["box"]
        return Detection(
            frame=f,
            track_id=b.track_id,
            x=b.x + st["vx"] * dt,
            y=b.y + st["vy"] * dt,
            w=b.w,
            h=b.h,
            conf=b.conf,
            class_id=b.class_id,
            visibility=1.0,
        )

    def _associate(tids: List[int], dets: List[Detection], f: int, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tids or not dets:
            return [], list(tids), list(range(len(dets)))
        BIG = 1e6
        cost = []
        for tid in tids:
            pred = _predict_box(active[tid], f)
            row = []
            for d in dets:
                iou = bbox_iou(pred, d)
                row.append(1.0 - iou if iou >= thresh else BIG)
            cost.append(row)
        pairs = hungarian_min_cost(cost)
        matched = []
        used_t = set()
        used_d = set()
        for r, c in pairs:
            if cost[r][c] < BIG * 0.5:
                matched.append((tids[r], c))
                used_t.add(tids[r])
                used_d.add(c)
        un_t = [t for t in tids if t not in used_t]
        un_d = [i for i in range(len(dets)) if i not in used_d]
        return matched, un_t, un_d

    for f in all_frames:
        # Expire stale tracks
        stale = [tid for tid, st in active.items() if (f - st["last_frame"]) > max_age]
        for tid in stale:
            del active[tid]

        frame_dets = det_by_frame[f]
        hi_dets = [d for d in frame_dets if d.conf >= high_conf]
        lo_dets = [d for d in frame_dets if low_conf <= d.conf < high_conf]

        # Stage 1: match high-confidence detections
        tids = sorted(active.keys())
        m1, un_t1, un_d1 = _associate(tids, hi_dets, f, iou_thresh)
        # Stage 2: recover remaining tracks with lower-confidence detections (ByteTrack core idea)
        m2, _, _ = _associate(un_t1, lo_dets, f, max(0.20, iou_thresh - 0.05))

        for tid, d_idx in m1:
            d = hi_dets[d_idx]
            prev = active[tid]
            dt = max(1, f - prev["last_frame"])
            vx = 0.5 * prev["vx"] + 0.5 * ((d.cx - prev["box"].cx) / dt)
            vy = 0.5 * prev["vy"] + 0.5 * ((d.cy - prev["box"].cy) / dt)
            det_out = Detection(f, tid, d.x, d.y, d.w, d.h, d.conf, d.class_id, 1.0)
            active[tid] = {"box": det_out, "vx": vx, "vy": vy, "last_frame": f}
            out.append(det_out)

        for tid, d_idx in m2:
            d = lo_dets[d_idx]
            prev = active[tid]
            dt = max(1, f - prev["last_frame"])
            vx = 0.5 * prev["vx"] + 0.5 * ((d.cx - prev["box"].cx) / dt)
            vy = 0.5 * prev["vy"] + 0.5 * ((d.cy - prev["box"].cy) / dt)
            det_out = Detection(f, tid, d.x, d.y, d.w, d.h, d.conf, d.class_id, 1.0)
            active[tid] = {"box": det_out, "vx": vx, "vy": vy, "last_frame": f}
            out.append(det_out)

        for d_idx in un_d1:
            d = hi_dets[d_idx]
            tid = next_tid
            next_tid += 1
            det_out = Detection(f, tid, d.x, d.y, d.w, d.h, d.conf, d.class_id, 1.0)
            active[tid] = {"box": det_out, "vx": 0.0, "vy": 0.0, "last_frame": f}
            out.append(det_out)

    return out


def render_mot17_benchmark_svg(summary_rows: List[Dict], per_seq_rows: List[Dict], out_svg: Path) -> None:
    """Create a crisp standalone publication-grade vector SVG summarizing external MOT17 validation."""
    W, H = 1220, 560
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="610" y="34" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#0f172a">'
        'Zero-Shot External Validation on Unseen MOT17 Benchmark (7 Sequences, Dhaka-Trained PCFG)</text>',
        '<text x="610" y="55" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">'
        'Zero retraining or threshold tuning on MOT17  |  100% same-class pedestrian multi-impersonation stress test</text>',
    ]

    # Panel A (Left): Mean HOTA, AssA, IDF1 horizontal comparison
    px0, py0, pw, ph = 240, 95, 360, 390
    parts.append(f'<text x="{px0 + pw/2:.1f}" y="82" text-anchor="middle" font-family="Segoe UI, Arial" font-size="13.5" font-weight="700" fill="#1e293b">A. Overall Association Quality (Mean % across 7 Seqs)</text>')
    # Axis range 45% to 75%
    min_v, max_v = 40.0, 72.0
    for tick in [40, 48, 56, 64, 72]:
        tx = px0 + (tick - min_v) / (max_v - min_v) * pw
        parts.append(f'<line x1="{tx:.1f}" y1="{py0}" x2="{tx:.1f}" y2="{py0 + ph}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" font-family="Segoe UI" font-size="10.5" fill="#64748b">{tick}%</text>')

    row_h = ph / len(summary_rows)
    for idx, r in enumerate(summary_rows):
        cy = py0 + idx * row_h + row_h * 0.5
        is_ours = "PCFG" in r["Method"]
        lbl_fw = "700" if is_ours else "500"
        lbl_col = "#1d4ed8" if is_ours else "#334155"
        parts.append(f'<text x="{px0 - 10}" y="{cy + 4:.1f}" text-anchor="end" font-family="Segoe UI" font-size="11.5" font-weight="{lbl_fw}" fill="{lbl_col}">{html.escape(r["Method"])}</text>')

        for b_i, (metric, col) in enumerate([("HOTA_Mean", "#2563eb"), ("IDF1_Mean", "#059669")]):
            val = float(r[metric])
            bw = max(2.0, min(pw, (val - min_v) / (max_v - min_v) * pw))
            by = cy - 13 + b_i * 15
            parts.append(f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="12" rx="2.5" fill="{col}" opacity="{"1.0" if is_ours else "0.78"}"/>')
            parts.append(f'<text x="{px0 + bw + 5:.1f}" y="{by + 10:.1f}" font-family="Segoe UI" font-size="10" font-weight="{"700" if is_ours else "500"}" fill="#0f172a">{val:.2f}%</text>')

    # Legend for Panel A
    parts.append(f'<rect x="{px0}" y="{py0 + ph + 32}" width="12" height="10" rx="2" fill="#2563eb"/>')
    parts.append(f'<text x="{px0 + 18}" y="{py0 + ph + 41}" font-family="Segoe UI" font-size="11" fill="#334155">HOTA (%)</text>')
    parts.append(f'<rect x="{px0 + 95}" y="{py0 + ph + 32}" width="12" height="10" rx="2" fill="#059669"/>')
    parts.append(f'<text x="{px0 + 113}" y="{py0 + ph + 41}" font-family="Segoe UI" font-size="11" fill="#334155">IDF1 (%)</text>')

    # Panel B (Right): Total Same-Class ID Switches (Lower is Better) across 7 Unseen MOT17 Sequences
    bx0, by0, bw_tot, bh = 700, 95, 480, 390
    parts.append(f'<text x="{bx0 + bw_tot/2:.1f}" y="82" text-anchor="middle" font-family="Segoe UI, Arial" font-size="13.5" font-weight="700" fill="#1e293b">B. Total Same-Class ID Switches Across 7 MOT17 Seqs (Lower = Better)</text>')

    label_map = {
        "Raw Base Tracker (Unstitched)": "Raw Base\nTracker",
        "Kalman Extrapolation": "Kalman\nExtrap.",
        "1st-Order Markov": "1st-Order\nMarkov",
        "Trigram (N-Gram)": "Trigram\n(N-Gram)",
        "3-State HMM (Viterbi)": "3-State\nHMM",
        "Dhaka PCFG (Ours, Zero-Shot)": "Dhaka PCFG\n(Zero-Shot)",
    }
    max_idsw = max(int(r["Total_IDSW"]) for r in summary_rows) * 1.18
    bar_w = (bw_tot - 36) / len(summary_rows)
    for idx, r in enumerate(summary_rows):
        val = int(r["Total_IDSW"])
        st_cnt = int(r.get("Total_Stitches", 0))
        h_bar = (val / max(max_idsw, 1.0)) * (bh - 42)
        x = bx0 + 22 + idx * bar_w
        y = by0 + (bh - 42) - h_bar
        is_ours = "PCFG" in r["Method"]
        fill = "#1d4ed8" if is_ours else ("#94a3b8" if "Raw" in r["Method"] else "#0d9488")
        parts.append(f'<rect x="{x + 10:.1f}" y="{y:.1f}" width="{bar_w - 20:.1f}" height="{h_bar:.1f}" rx="4" fill="{fill}"/>')
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{y - 7:.1f}" text-anchor="middle" font-family="Segoe UI" font-size="11.5" font-weight="700" fill="#0f172a">{val:,}</text>')
        if st_cnt > 0:
            parts.append(f'<text x="{x + bar_w/2:.1f}" y="{y + 18:.1f}" text-anchor="middle" font-family="Segoe UI" font-size="9.5" font-weight="600" fill="#ffffff">{st_cnt:,} merges</text>')
        short_lbl = label_map.get(r["Method"], r["Method"])
        for li, ln in enumerate(short_lbl.split("\n")):
            parts.append(f'<text x="{x + bar_w/2:.1f}" y="{by0 + bh - 23 + li * 13:.1f}" text-anchor="middle" font-family="Segoe UI" font-size="10.2" font-weight="{"700" if is_ours else "500"}" fill="{"#1d4ed8" if is_ours else "#334155"}">{html.escape(ln)}</text>')

    parts.append(f'<line x1="{bx0 + 18}" y1="{by0 + bh - 42}" x2="{bx0 + bw_tot}" y2="{by0 + bh - 42}" stroke="#334155" stroke-width="1.3"/>')
    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    mot17_root = ROOT_DIR / "data" / "external_mot17" / "train"
    pcfg_json = ROOT_DIR / "models" / "pcfg" / "dhaka_visual_only_pcfg.json"
    out_root = ROOT_DIR / "external_mot17_outputs"
    tbl_dir = out_root / "tables"
    fig_dir = out_root / "figures"
    tree_dir = out_root / "parse_trees"
    for d in (tbl_dir, fig_dir, tree_dir):
        d.mkdir(parents=True, exist_ok=True)

    seq_dirs = sorted(mot17_root.glob("MOT17-*-SDP"))
    if not seq_dirs:
        raise FileNotFoundError(f"No MOT17-*-SDP directories found under {mot17_root}")

    print(f"[MOT17] Loading {len(seq_dirs)} unseen official MOT17-SDP sequences (zero-shot validation)...")
    seqs = [load_mot17_sequence(sd, target_fps=10.0) for sd in seq_dirs]

    # Run deterministic online base tracker once per sequence
    for s in seqs:
        s["raw_dets"] = run_online_bytetrack_style_iou(s["det_by_frame"])
        print(
            f"  - {s['name']:14s}: eff_fps={s['eff_fps']:4.1f} | "
            f"gt_boxes={len(s['gt_dets']):6,d} | raw_boxes={len(s['raw_dets']):6,d} | "
            f"raw_ids={len({d.track_id for d in s['raw_dets']}):4d}"
        )

    methods = [
        ("Raw Base Tracker (Unstitched)", lambda fps: None),
        ("Kalman Extrapolation", lambda fps: KalmanStitcher(fps=fps, max_gap_sec=4.0)),
        ("1st-Order Markov", lambda fps: MarkovStitcher(fps=fps, max_gap_sec=4.0)),
        ("Trigram (N-Gram)", lambda fps: NGramStitcher(fps=fps, max_gap_sec=4.0)),
        ("3-State HMM (Viterbi)", lambda fps: HMMStitcher(fps=fps, max_gap_sec=4.0)),
        (
            "Dhaka PCFG (Ours, Zero-Shot)",
            lambda fps: MultimodalPCFGStitcher.load_json(
                pcfg_json, fps=fps, max_gap_sec=4.0, use_audio=False
            ),
        ),
    ]

    per_seq_rows: List[Dict] = []
    by_method: Dict[str, List[Dict]] = defaultdict(list)

    for m_name, factory in methods:
        for s in seqs:
            t0 = time.perf_counter()
            stitcher = factory(s["eff_fps"])
            if stitcher is None:
                pred_dets = s["raw_dets"]
                n_stitches = 0
                accepted = []
            else:
                pred_dets, accepted, _ = stitcher.stitch(s["raw_dets"], audio_timeline=None, interpolate_gaps=False)
                n_stitches = accepted if isinstance(accepted, int) else len(accepted)
            rt_ms = (time.perf_counter() - t0) * 1000.0

            metrics = evaluate_mot(s["gt_dets"], pred_dets, compute_hota=True)
            row = {
                "Sequence": s["name"],
                "Method": m_name,
                "Eff_FPS": round(s["eff_fps"], 2),
                "GT_Boxes": len(s["gt_dets"]),
                "HOTA": metrics["HOTA"],
                "DetA": metrics["DetA"],
                "AssA": metrics["AssA"],
                "IDF1": metrics["IDF1"],
                "MOTA": metrics["MOTA"],
                "IDSW": metrics["IDSW"],
                "SameClass_IDSW": metrics["SameClass_IDSW"],
                "Pred_IDs": metrics.get("Pred_IDs", len({d.track_id for d in pred_dets})),
                "Stitches": n_stitches,
                "Runtime_ms": round(rt_ms, 2),
            }
            per_seq_rows.append(row)
            by_method[m_name].append(row)

            # Save top 2 syntactic XAI SVG parse trees per sequence for our zero-shot PCFG
            if "PCFG" in m_name and isinstance(accepted, list) and accepted:
                top_cands = sorted(accepted, key=lambda c: c.llr, reverse=True)[:2]
                for ci, cand in enumerate(top_cands, start=1):
                    render_parse_tree_svg(
                        cand,
                        out_svg_path=tree_dir / f"{s['name']}_zeroshot_tree_{ci:02d}_t{cand.pre_id}_to_t{cand.post_id}.svg",
                    )

        avg_h = sum(r["HOTA"] for r in by_method[m_name]) / len(seqs)
        avg_i = sum(r["IDF1"] for r in by_method[m_name]) / len(seqs)
        tot_sw = sum(r["IDSW"] for r in by_method[m_name])
        print(f"[RESULT] {m_name:30s} | HOTA={avg_h:6.2f}% | IDF1={avg_i:6.2f}% | Total_IDSW={tot_sw:4d}")

    # Save Table 01: Per-sequence
    with (tbl_dir / "01_mot17_per_sequence.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seq_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seq_rows)

    # Save Table 02: Overall summary + 95% CIs (t_0.975, df=6 = 2.4469)
    t_crit = 2.4469
    summary_rows: List[Dict] = []
    for m_name, _ in methods:
        rows = by_method[m_name]
        n = len(rows)

        def mean_ci(key: str) -> Tuple[float, str]:
            vals = [float(r[key]) for r in rows]
            mu = sum(vals) / n
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(n - 1, 1))
            half = t_crit * sd / math.sqrt(n)
            return round(mu, 2), f"[{mu - half:.2f}, {mu + half:.2f}]"

        h_m, h_ci = mean_ci("HOTA")
        a_m, _ = mean_ci("AssA")
        i_m, i_ci = mean_ci("IDF1")
        mo_m, _ = mean_ci("MOTA")
        summary_rows.append({
            "Method": m_name,
            "HOTA_Mean": h_m,
            "HOTA_CI95": h_ci,
            "AssA_Mean": a_m,
            "IDF1_Mean": i_m,
            "IDF1_CI95": i_ci,
            "MOTA_Mean": mo_m,
            "Total_IDSW": sum(int(r["IDSW"]) for r in rows),
            "Total_Stitches": sum(int(r["Stitches"]) for r in rows),
            "Mean_Runtime_ms": round(sum(float(r["Runtime_ms"]) for r in rows) / n, 2),
        })

    with (tbl_dir / "02_mot17_summary_ci95.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Save Table 03: Paired statistical significance tests (Zero-Shot Dhaka PCFG vs every baseline)
    ours_name = "Dhaka PCFG (Ours, Zero-Shot)"
    ours_rows = by_method[ours_name]
    sig_rows: List[Dict] = []
    for m_name, _ in methods:
        if m_name == ours_name:
            continue
        base_rows = by_method[m_name]
        dh, _, hp = paired_ttest_and_wilcoxon([r["HOTA"] for r in ours_rows], [r["HOTA"] for r in base_rows])
        di, _, ip = paired_ttest_and_wilcoxon([r["IDF1"] for r in ours_rows], [r["IDF1"] for r in base_rows])
        dsw, _, swp = paired_ttest_and_wilcoxon([r["IDSW"] for r in base_rows], [r["IDSW"] for r in ours_rows])
        w_idsw_p = _exact_wilcoxon_p([r["IDSW"] - o["IDSW"] for r, o in zip(base_rows, ours_rows)])
        sig_rows.append({
            "Comparison": f"{ours_name} vs. {m_name}",
            "Delta_HOTA": round(dh, 3),
            "HOTA_t_p": round(hp, 5),
            "Delta_IDF1": round(di, 3),
            "IDF1_t_p": round(ip, 5),
            "IDSW_Reduced_PerSeq": round(dsw, 2),
            "IDSW_t_p": round(swp, 5),
            "IDSW_Wilcoxon_p": round(w_idsw_p, 5),
        })

    with (tbl_dir / "03_mot17_significance_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
        w.writeheader()
        w.writerows(sig_rows)

    # Vector SVG figure
    render_mot17_benchmark_svg(summary_rows, per_seq_rows, fig_dir / "fig01_external_mot17_benchmark.svg")

    # Markdown summary report
    raw_tot = summary_rows[0]["Total_IDSW"]
    ours_tot = summary_rows[-1]["Total_IDSW"]
    idsw_drop_pct = 100.0 * (raw_tot - ours_tot) / max(raw_tot, 1)
    total_gt_boxes = sum(len(s["gt_dets"]) for s in seqs)

    md = [
        "# CSE713: Zero-Shot External MOT17 Generalizability Validation",
        "",
        f"- **External Unseen Dataset:** Official MOT17 Benchmark (`7` public sequences: `MOT17-02-SDP`, `04`, `05`, `09`, `10`, `11`, `13`; `{total_gt_boxes:,}` evaluated pedestrian ground-truth boxes at ~10 FPS).",
        "- **Zero-Shot Protocol:** Loaded `models/pcfg/dhaka_visual_only_pcfg.json` trained **exclusively** on 4 Dhaka Bangladesh vehicle CCTV cameras — **zero retraining, zero rule editing, and zero threshold tuning on MOT17**.",
        "- **Same-Class Multi-Impersonation Stress Test:** All MOT17 targets share a single object class (`pedestrian`), directly testing cross-domain generalization under dense same-class occlusion.",
        f"- **Headline Zero-Shot Result:** Dhaka-trained PCFG reduced total ID switches from **`{raw_tot:,}` -> `{ours_tot:,}` (`-{idsw_drop_pct:.1f}%`)**, lifting mean `IDF1` (`{summary_rows[0]['IDF1_Mean']:.2f}% -> {summary_rows[-1]['IDF1_Mean']:.2f}%`) and `HOTA` (`{summary_rows[0]['HOTA_Mean']:.2f}% -> {summary_rows[-1]['HOTA_Mean']:.2f}%`) on unseen non-Dhaka footage.",
        "",
        "## 1. Overall External MOT17 Summary (Mean Across 7 Unseen Sequences + 95% CI)",
        "| Method | HOTA (%) | HOTA 95% CI | AssA (%) | IDF1 (%) | IDF1 95% CI | MOTA (%) | Total IDSW | Total Stitches | Mean Runtime (ms) |",
        "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['Method']} | {r['HOTA_Mean']:.2f} | {r['HOTA_CI95']} | {r['AssA_Mean']:.2f} | "
            f"{r['IDF1_Mean']:.2f} | {r['IDF1_CI95']} | {r['MOTA_Mean']:.2f} | {r['Total_IDSW']:,} | "
            f"{r['Total_Stitches']:,} | {r['Mean_Runtime_ms']:,.2f} |"
        )

    md.extend([
        "",
        "## 2. Paired Significance Tests (Zero-Shot Dhaka PCFG vs. Baselines, n = 7 Sequences)",
        "| Comparison | Delta HOTA | HOTA p (t-test) | Delta IDF1 | IDF1 p (t-test) | IDSW Reduced / Seq | IDSW p (t-test) | IDSW p (Wilcoxon) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in sig_rows:
        md.append(
            f"| {r['Comparison']} | {r['Delta_HOTA']:+.3f} | {r['HOTA_t_p']:.5f} | "
            f"{r['Delta_IDF1']:+.3f} | {r['IDF1_t_p']:.5f} | {r['IDSW_Reduced_PerSeq']:+.2f} | "
            f"{r['IDSW_t_p']:.5f} | {r['IDSW_Wilcoxon_p']:.5f} |"
        )

    md.extend([
        "",
        "## 3. Per-Sequence Breakdown (Zero-Shot Dhaka PCFG vs. Raw Base Tracker)",
        "| Sequence | Method | Eff FPS | GT Boxes | HOTA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Stitches |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for s in seqs:
        for m_name in ("Raw Base Tracker (Unstitched)", ours_name):
            r = next(x for x in per_seq_rows if x["Sequence"] == s["name"] and x["Method"] == m_name)
            md.append(
                f"| {r['Sequence']} | {r['Method']} | {r['Eff_FPS']:.1f} | {r['GT_Boxes']:,} | "
                f"{r['HOTA']:.2f} | {r['AssA']:.2f} | {r['IDF1']:.2f} | {r['MOTA']:.2f} | {r['IDSW']:,} | {r['Stitches']:,} |"
            )

    md_text = "\n".join(md) + "\n"
    (out_root / "External_MOT17_Validation_Summary.md").write_text(md_text, encoding="utf-8")
    (ROOT_DIR / "docs" / "External_MOT17_Validation_Summary.md").write_text(md_text, encoding="utf-8")
    print(f"[MOT17] Complete! Saved summary to docs/External_MOT17_Validation_Summary.md and {fig_dir / 'fig01_external_mot17_benchmark.svg'}")


if __name__ == "__main__":
    main()
