"""Generate crisp publication-grade vector SVG figures from 4-fold LOCO-CV CSV tables."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
TDIR = ROOT_DIR / "pcfg_benchmark_outputs" / "tables"
FDIR = ROOT_DIR / "pcfg_benchmark_outputs" / "figures"


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build_fig01_summary(summary_rows: List[Dict[str, str]], out_svg: Path) -> None:
    """3-panel vector SVG: IDF1 (%), Occlusion Stitch F1 (%), Total & Same-Class IDSW."""
    W, top_m, row_h = 1160, 74, 42
    n = len(summary_rows)
    H = top_m + n * row_h + 64
    left_m = 250

    p1_x, p1_w = left_m, 260          # IDF1 (91%..96%)
    p2_x, p2_w = left_m + 315, 240    # Stitch F1 (0%..55%)
    p3_x, p3_w = left_m + 610, 250    # Total IDSW + SameClass IDSW (0..35)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a">4-Fold Leave-One-Camera-Out CV: Dhaka CCTV Tracklet-Stitching Benchmark (n = 6 Clips, 4 Cameras)</text>',
        f'<text x="{p1_x + p1_w/2:.1f}" y="54" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="#1e293b">Mean IDF1 (%, higher better)</text>',
        f'<text x="{p2_x + p2_w/2:.1f}" y="54" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="#1e293b">Occlusion Stitch F1 (%, higher better)</text>',
        f'<text x="{p3_x + p3_w/2:.1f}" y="54" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="#1e293b">ID Switches: Total / Same-Class (lower better)</text>',
    ]

    # Grid lines
    for tk in [92, 93, 94, 95, 96]:
        gx = p1_x + (tk - 92.0) / 4.0 * p1_w
        parts.append(f'<line x1="{gx:.1f}" y1="{top_m}" x2="{gx:.1f}" y2="{top_m + n*row_h}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{top_m + n*row_h + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#475569">{tk}%</text>')

    for tk in [0, 15, 30, 45, 55]:
        gx = p2_x + (tk / 55.0) * p2_w
        parts.append(f'<line x1="{gx:.1f}" y1="{top_m}" x2="{gx:.1f}" y2="{top_m + n*row_h}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{top_m + n*row_h + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#475569">{tk}%</text>')

    for tk in [0, 10, 20, 30, 35]:
        gx = p3_x + (tk / 35.0) * p3_w
        parts.append(f'<line x1="{gx:.1f}" y1="{top_m}" x2="{gx:.1f}" y2="{top_m + n*row_h}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{top_m + n*row_h + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#475569">{tk}</text>')

    for idx, r in enumerate(summary_rows):
        y0 = top_m + idx * row_h
        mname = r["Method"]
        is_ours = "LOCO-CV MLE, Ours" in mname
        idf1 = float(r["IDF1_Mean"])
        sf1 = float(r["Stitch_F1"])
        idsw = int(r["Total_IDSW"])
        same_idsw = int(r["Total_SameCls_IDSW"])

        if is_ours:
            parts.append(f'<rect x="12" y="{y0+2}" width="{W-24}" height="{row_h-4}" rx="4" fill="#eff6ff"/>')

        fw = "bold" if is_ours else "normal"
        lc = "#1d4ed8" if is_ours else "#0f172a"
        parts.append(f'<text x="{left_m - 12}" y="{y0 + 25}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="{fw}" fill="{lc}">{mname}</text>')

        # Panel 1: IDF1
        w1 = max(4.0, min(p1_w, (max(92.0, idf1) - 92.0) / 4.0 * p1_w))
        c1 = "#1d4ed8" if is_ours else "#64748b"
        parts.append(f'<rect x="{p1_x}" y="{y0 + 10}" width="{w1:.1f}" height="20" rx="3" fill="{c1}" opacity="0.9"/>')
        parts.append(f'<text x="{p1_x + w1 + 5:.1f}" y="{y0 + 24}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="{fw}" fill="#0f172a">{idf1:.2f}%</text>')

        # Panel 2: Stitch F1
        w2 = max(2.0, min(p2_w, (sf1 / 55.0) * p2_w))
        c2 = "#047857" if is_ours else "#0ea5e9"
        parts.append(f'<rect x="{p2_x}" y="{y0 + 10}" width="{w2:.1f}" height="20" rx="3" fill="{c2}" opacity="0.88"/>')
        parts.append(f'<text x="{p2_x + w2 + 5:.1f}" y="{y0 + 24}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="{fw}" fill="#0f172a">{sf1:.1f}%</text>')

        # Panel 3: Total IDSW (light amber/red) + Same-Class IDSW overlay (darker)
        w3 = max(2.0, (idsw / 35.0) * p3_w)
        w3s = max(2.0, (same_idsw / 35.0) * p3_w)
        c3_tot = "#f59e0b" if not is_ours else "#10b981"
        c3_same = "#b91c1c" if not is_ours else "#065f46"
        parts.append(f'<rect x="{p3_x}" y="{y0 + 10}" width="{w3:.1f}" height="20" rx="3" fill="{c3_tot}" opacity="0.72"/>')
        parts.append(f'<rect x="{p3_x}" y="{y0 + 10}" width="{w3s:.1f}" height="20" rx="3" fill="{c3_same}" opacity="0.90"/>')
        parts.append(f'<text x="{p3_x + w3 + 6:.1f}" y="{y0 + 24}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="{fw}" fill="#0f172a">{idsw} ({same_idsw} same-cls)</text>')

    ly = top_m + n * row_h + 42
    parts.append(f'<rect x="{p3_x}" y="{ly-10}" width="12" height="12" fill="#f59e0b" opacity="0.72"/><text x="{p3_x+16}" y="{ly}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#334155">Total IDSW</text>')
    parts.append(f'<rect x="{p3_x+100}" y="{ly-10}" width="12" height="12" fill="#b91c1c" opacity="0.90"/><text x="{p3_x+116}" y="{ly}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#334155">Same-Class (Multi-Impersonation) IDSW</text>')
    parts.append("</svg>")
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def build_fig02_per_camera(seq_rows: List[Dict[str, str]], out_svg: Path) -> None:
    """Per-camera IDSW reduction chart: Raw ByteTrack vs. Multimodal PCFG (LOCO-CV MLE)."""
    by_cam_raw: Dict[str, int] = defaultdict(int)
    by_cam_mm: Dict[str, int] = defaultdict(int)
    by_cam_idf1_raw: Dict[str, List[float]] = defaultdict(list)
    by_cam_idf1_mm: Dict[str, List[float]] = defaultdict(list)

    for r in seq_rows:
        cam = r["Camera"]
        if r["Method"] == "Raw ByteTrack (Unstitched)":
            by_cam_raw[cam] += int(r["IDSW"])
            by_cam_idf1_raw[cam].append(float(r["IDF1"]))
        elif r["Method"] == "Multimodal PCFG (LOCO-CV MLE, Ours)":
            by_cam_mm[cam] += int(r["IDSW"])
            by_cam_idf1_mm[cam].append(float(r["IDF1"]))

    cams = sorted(by_cam_raw.keys())
    cam_labels = {
        "ch091": "ch091 (Arterial)",
        "ch092": "ch092 (Dense Jct)",
        "ch093": "ch093 (Center Pole)",
        "ch095": "ch095 (Yellow Box)",
    }

    W, H = 920, 380
    p1_x, p1_w = 70, 360
    p2_x, p2_w = 500, 360
    base_y = 305
    chart_h = 215
    max_sw = max(max(by_cam_raw.values()), 1) + 3

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="15.5" font-weight="bold" fill="#0f172a">Held-Out Camera Generalization (4-Fold LOCO-CV): Raw ByteTrack vs. Multimodal PCFG</text>',
        f'<text x="{p1_x + p1_w/2:.1f}" y="58" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="#1e293b">ID Switches per Held-Out Camera (lower better)</text>',
        f'<text x="{p2_x + p2_w/2:.1f}" y="58" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="#1e293b">Mean IDF1 per Held-Out Camera (%, higher better)</text>',
        f'<line x1="{p1_x}" y1="{base_y}" x2="{p1_x+p1_w}" y2="{base_y}" stroke="#334155" stroke-width="1.2"/>',
        f'<line x1="{p2_x}" y1="{base_y}" x2="{p2_x+p2_w}" y2="{base_y}" stroke="#334155" stroke-width="1.2"/>',
    ]

    step1 = p1_w / len(cams)
    step2 = p2_w / len(cams)
    bw = 28

    for idx, cam in enumerate(cams):
        # Panel 1: IDSW bars
        cx1 = p1_x + (idx + 0.5) * step1
        h_raw = (by_cam_raw[cam] / max_sw) * chart_h
        h_mm = (by_cam_mm[cam] / max_sw) * chart_h
        parts.append(f'<rect x="{cx1 - bw - 2:.1f}" y="{base_y - h_raw:.1f}" width="{bw}" height="{h_raw:.1f}" rx="2" fill="#94a3b8"/>')
        parts.append(f'<text x="{cx1 - bw/2 - 2:.1f}" y="{base_y - h_raw - 5:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#334155">{by_cam_raw[cam]}</text>')
        parts.append(f'<rect x="{cx1 + 2:.1f}" y="{base_y - h_mm:.1f}" width="{bw}" height="{h_mm:.1f}" rx="2" fill="#1d4ed8"/>')
        parts.append(f'<text x="{cx1 + bw/2 + 2:.1f}" y="{base_y - h_mm - 5:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#1d4ed8">{by_cam_mm[cam]}</text>')
        parts.append(f'<text x="{cx1:.1f}" y="{base_y + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#0f172a">{cam_labels.get(cam, cam)}</text>')

        # Panel 2: Mean IDF1 bars (80%..100% range)
        cx2 = p2_x + (idx + 0.5) * step2
        ir = sum(by_cam_idf1_raw[cam]) / len(by_cam_idf1_raw[cam])
        im = sum(by_cam_idf1_mm[cam]) / len(by_cam_idf1_mm[cam])
        hr2 = max(4.0, (max(80.0, ir) - 80.0) / 20.0 * chart_h)
        hm2 = max(4.0, (max(80.0, im) - 80.0) / 20.0 * chart_h)
        parts.append(f'<rect x="{cx2 - bw - 2:.1f}" y="{base_y - hr2:.1f}" width="{bw}" height="{hr2:.1f}" rx="2" fill="#94a3b8"/>')
        parts.append(f'<text x="{cx2 - bw/2 - 2:.1f}" y="{base_y - hr2 - 5:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="9.5" fill="#334155">{ir:.1f}</text>')
        parts.append(f'<rect x="{cx2 + 2:.1f}" y="{base_y - hm2:.1f}" width="{bw}" height="{hm2:.1f}" rx="2" fill="#047857"/>')
        parts.append(f'<text x="{cx2 + bw/2 + 2:.1f}" y="{base_y - hm2 - 5:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="9.5" font-weight="bold" fill="#047857">{im:.1f}</text>')
        parts.append(f'<text x="{cx2:.1f}" y="{base_y + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#0f172a">{cam_labels.get(cam, cam)}</text>')

    ly = 356
    parts.append(f'<rect x="300" y="{ly-10}" width="12" height="12" fill="#94a3b8"/><text x="318" y="{ly}" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#0f172a">Raw ByteTrack (Unstitched)</text>')
    parts.append(f'<rect x="505" y="{ly-10}" width="12" height="12" fill="#1d4ed8"/><text x="523" y="{ly}" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#0f172a">Multimodal PCFG (IDSW / IDF1)</text>')
    parts.append("</svg>")
    out_svg.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    FDIR.mkdir(parents=True, exist_ok=True)
    build_fig01_summary(read_csv_rows(TDIR / "02_loco_cv_method_summary_ci95.csv"), FDIR / "fig01_loco_cv_mot_benchmark.svg")
    build_fig02_per_camera(read_csv_rows(TDIR / "01_loco_cv_per_sequence.csv"), FDIR / "fig02_loco_cv_per_camera_idsw.svg")
    print("Generated fig01_loco_cv_mot_benchmark.svg and fig02_loco_cv_per_camera_idsw.svg cleanly.")
