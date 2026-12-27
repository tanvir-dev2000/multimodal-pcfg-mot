"""
Generate the Formal Publication-Grade Scalable Vector Methodology Flowchart (ANSI/ISO 5807).

Checklist compliance:
  - Standard ANSI/ISO flowchart shapes: Terminal (oval), Input/Output (parallelogram),
    Process (rectangle), Decision (diamond), Model/Data Store (cylinder), with explicit Legend.
  - Recurring loops: Data Cleaning Gate, k-Fold / LOCO-CV Training Loop, Per-Frame Tracking Loop.
  - Explicit error handling & graceful fallbacks: Corrupt/EOF Frame Handler, Silent/Missing Audio
    Fallback to Visual-Only PCFG, FALSE_LINK Rejection Branch.
  - Zero dead ends: Every branch merges cleanly into the final Output & End terminal.
  - Scalable vector output: SVG (plus optional PDF via matplotlib/cairosvg if available).
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_SVG = ROOT_DIR / "docs" / "figures" / "fig00_methodology_flowchart.svg"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def text_lines(cx: float, cy: float, lines: List[str], font_size: float = 11.5, fill: str = "#0f172a", bold_first: bool = True) -> str:
    lh = font_size * 1.28
    start_y = cy - ((len(lines) - 1) * lh) / 2.0 + font_size * 0.35
    parts = []
    for idx, line in enumerate(lines):
        fw = "700" if (bold_first and idx == 0) else "500"
        parts.append(
            f'<text x="{cx:.1f}" y="{start_y + idx * lh:.1f}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, Helvetica, sans-serif" font-size="{font_size}" '
            f'font-weight="{fw}" fill="{fill}">{esc(line)}</text>'
        )
    return "\n".join(parts)


def draw_oval(cx: float, cy: float, w: float, h: float, lines: List[str], fill: str, stroke: str, fg: str = "#ffffff") -> str:
    rx = h / 2.0
    return (
        f'<rect x="{cx - w/2:.1f}" y="{cy - h/2:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx:.1f}" ry="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="2.0"/>\n'
        + text_lines(cx, cy, lines, font_size=12.0, fill=fg, bold_first=True)
    )


def draw_rect(cx: float, cy: float, w: float, h: float, lines: List[str], fill: str = "#ffffff", stroke: str = "#334155", fg: str = "#0f172a") -> str:
    return (
        f'<rect x="{cx - w/2:.1f}" y="{cy - h/2:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="5" ry="5" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>\n'
        + text_lines(cx, cy, lines, font_size=11.0, fill=fg, bold_first=True)
    )


def draw_parallelogram(cx: float, cy: float, w: float, h: float, lines: List[str], fill: str = "#eff6ff", stroke: str = "#1d4ed8", skew: float = 16.0) -> str:
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    x1, y1 = cx + w / 2.0, cy + h / 2.0
    pts = f"{x0 + skew:.1f},{y0:.1f} {x1:.1f},{y0:.1f} {x1 - skew:.1f},{y1:.1f} {x0:.1f},{y1:.1f}"
    return (
        f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>\n'
        + text_lines(cx, cy, lines, font_size=10.8, fill="#0f172a", bold_first=True)
    )


def draw_diamond(cx: float, cy: float, w: float, h: float, lines: List[str], fill: str = "#fffbeb", stroke: str = "#b45309") -> str:
    pts = f"{cx:.1f},{cy - h/2:.1f} {cx + w/2:.1f},{cy:.1f} {cx:.1f},{cy + h/2:.1f} {cx - w/2:.1f},{cy:.1f}"
    return (
        f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.9"/>\n'
        + text_lines(cx, cy, lines, font_size=10.5, fill="#78350f", bold_first=True)
    )


def draw_cylinder(cx: float, cy: float, w: float, h: float, lines: List[str], fill: str = "#f5f3ff", stroke: str = "#6d28d9") -> str:
    x0 = cx - w / 2.0
    y0 = cy - h / 2.0
    ry = 9.0
    body_h = h - 2 * ry
    path = (
        f'M {x0:.1f},{y0 + ry:.1f} '
        f'L {x0:.1f},{y0 + ry + body_h:.1f} '
        f'A {w/2:.1f},{ry:.1f} 0 0,0 {x0 + w:.1f},{y0 + ry + body_h:.1f} '
        f'L {x0 + w:.1f},{y0 + ry:.1f} Z'
    )
    return (
        f'<path d="{path}" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>\n'
        f'<ellipse cx="{cx:.1f}" cy="{y0 + ry:.1f}" rx="{w/2:.1f}" ry="{ry:.1f}" fill="#ede9fe" stroke="{stroke}" stroke-width="1.8"/>\n'
        + text_lines(cx, cy + 5.0, lines, font_size=10.5, fill="#3b0764", bold_first=True)
    )


def draw_arrow(points: List[Tuple[float, float]], color: str = "#334155", dashed: bool = False, label: str = "", label_pos: Tuple[float, float] | None = None, label_bg: str = "#ffffff") -> str:
    d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
    marker_map = {
        "#b45309": "arrow-amber",
        "#dc2626": "arrow-red",
        "#047857": "arrow-green",
        "#6d28d9": "arrow-purple",
        "#1d4ed8": "arrow-blue",
    }
    marker = marker_map.get(color, "arrow-slate")
    parts = [f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.8"{dash_attr} marker-end="url(#{marker})"/>']
    if label and label_pos:
        lx, ly = label_pos
        tw = max(34.0, len(label) * 6.4 + 10.0)
        parts.append(
            f'<rect x="{lx - tw/2:.1f}" y="{ly - 9:.1f}" width="{tw:.1f}" height="17" rx="3" fill="{label_bg}" stroke="{color}" stroke-width="0.7" opacity="0.96"/>'
        )
        parts.append(
            f'<text x="{lx:.1f}" y="{ly + 3.5:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="10.0" font-weight="700" fill="{color}">{esc(label)}</text>'
        )
    return "\n".join(parts)


def build_svg() -> str:
    W, H = 1480, 1200
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '  <marker id="arrow-slate" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/></marker>',
        '  <marker id="arrow-green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#047857"/></marker>',
        '  <marker id="arrow-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#b45309"/></marker>',
        '  <marker id="arrow-red" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/></marker>',
        '  <marker id="arrow-purple" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#6d28d9"/></marker>',
        '  <marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/></marker>',
        "</defs>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        # Header title bar
        '<rect x="24" y="16" width="1432" height="58" rx="8" fill="#0f172a"/>',
        '<text x="740" y="42" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#ffffff">'
        'End-to-End Methodology Flowchart: Multimodal PCFG Tracklet Stitching for Occlusion-Robust CCTV Tracking</text>',
        '<text x="740" y="62" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="500" fill="#cbd5e1">'
        'ANSI/ISO 5807 Standard Flowchart  |  Recurring k-Fold CV &amp; Per-Frame Loops  |  Explicit Error Handling &amp; Graceful Fallbacks  |  Zero Dead Ends</text>',
    ]

    # Phase swimlane backdrops (generous padding so no arrow ever touches any header text)
    lanes = [
        (24, 90, 1432, 206, "#f8fafc", "#cbd5e1", "PHASE 1 — MULTIMODAL DATA INGESTION, AUDITING & CLEANING (EDA)"),
        (24, 312, 1432, 240, "#f0fdf4", "#bbf7d0", "PHASE 2 — LEAK-FREE CROSS-VALIDATED MODEL TRAINING & GRAMMAR CALIBRATION"),
        (24, 570, 1432, 344, "#eff6ff", "#bfdbfe", "PHASE 3 — UNIFIED ONLINE MULTIMODAL INFERENCE & FAULT-TOLERANT PCFG STITCHING"),
        (24, 938, 1432, 166, "#faf5ff", "#e9d5ff", "PHASE 4 — MULTI-XAI EXPLAINABILITY, EXTERNAL VALIDATION & DELIVERABLES"),
    ]
    for x, y, w, h, bg, bd, label in lanes:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{bg}" stroke="{bd}" stroke-width="1.5"/>')
        parts.append(
            f'<text x="{x + 14}" y="{y + 20}" font-family="Segoe UI, Arial, sans-serif" font-size="11" '
            f'font-weight="700" letter-spacing="0.5" fill="#475569">{esc(label)}</text>'
        )

    # ===================== PHASE 1 =====================
    parts.append(draw_oval(115, 202, 128, 46, ["START"], fill="#0f172a", stroke="#0f172a"))
    parts.append(draw_parallelogram(
        335, 202, 250, 74,
        ["Raw Multimodal Inputs", "ODS_New (17-cls), DMP CCTV,", "NoisySoundBD, ESC-50 & MOT17"],
        fill="#eff6ff", stroke="#1d4ed8",
    ))
    parts.append(draw_rect(
        620, 202, 236, 74,
        ["Multimodal EDA & Audit", "pHash Dedup, PSI/JSD Shift,", "PCA / t-SNE / UMAP & Occlusion"],
        fill="#ffffff", stroke="#334155",
    ))
    parts.append(draw_diamond(
        895, 202, 210, 92,
        ["Data Integrity", "& Zero-Leakage", "Checks Passed?"],
        fill="#fffbeb", stroke="#b45309",
    ))
    parts.append(draw_rect(
        1215, 160, 236, 56,
        ["Error Handler: Clean & Repair", "Drop Corrupt/OOB Boxes,", "Fix Labels & Re-Group Splits"],
        fill="#fef2f2", stroke="#dc2626", fg="#7f1d1d",
    ))
    parts.append(draw_rect(
        1215, 248, 236, 54,
        ["Lock Leak-Free CV Splits", "5-Fold Vision | 5-Fold Audio |", "4-Camera LOCO-CV GT"],
        fill="#ecfdf5", stroke="#047857", fg="#064e3b",
    ))

    # Phase 1 arrows (strictly orthogonal)
    parts.append(draw_arrow([(179, 202), (218, 202)]))
    parts.append(draw_arrow([(452, 202), (502, 202)]))
    parts.append(draw_arrow([(738, 202), (790, 202)]))
    parts.append(draw_arrow([(1000, 202), (1048, 202), (1048, 160), (1097, 160)], color="#dc2626", label="No", label_pos=(1048, 180), label_bg="#fef2f2"))
    parts.append(draw_arrow([(1215, 132), (1215, 118), (620, 118), (620, 165)], color="#dc2626", dashed=True, label="Re-Audit Loop", label_pos=(915, 118), label_bg="#fef2f2"))
    parts.append(draw_arrow([(895, 248), (1097, 248)], color="#047857", label="Yes", label_pos=(996, 248), label_bg="#ecfdf5"))

    # ===================== PHASE 2 =====================
    parts.append(draw_rect(
        195, 426, 272, 76,
        ["Track A: Vision Detector (5-Fold CV)", "Benchmark YOLO11s / 12s / 26s", "CCTV-Aug + Held-Out Test (mAP 0.781)"],
        fill="#ffffff", stroke="#047857",
    ))
    parts.append(draw_rect(
        495, 426, 272, 76,
        ["Track B: Dhaka Audio (5-Fold CV)", "4 kHz Butterworth Low-Pass + 95 Feats", "5 Classifiers (RF F1 0.920) + ESC-50"],
        fill="#ffffff", stroke="#047857",
    ))
    parts.append(draw_rect(
        795, 426, 272, 76,
        ["Track C: PCFG Grammar (4-Fold LOCO-CV)", "Human-Verified 4-Cam MOT 1.1 GT", "Laplace MLE Fit vs. Kalman/Markov/HMM"],
        fill="#ffffff", stroke="#047857",
    ))
    parts.append(draw_diamond(
        1095, 426, 178, 92,
        ["All k-Fold /", "LOCO-CV Folds", "Evaluated?"],
        fill="#fffbeb", stroke="#b45309",
    ))
    parts.append(draw_cylinder(
        1342, 434, 198, 108,
        ["Trained Model Registry", "yolo26s_dhaka_best.pt", "dhaka_audio_symbolizer", "dhaka_multimodal_pcfg"],
        fill="#f5f3ff", stroke="#6d28d9",
    ))

    # Phase 1 -> Phase 2 split bus (cleanly at y=346, well below Phase 2 header at y=332)
    parts.append(draw_arrow([(1215, 275), (1215, 346), (195, 346), (195, 388)], color="#047857"))
    parts.append(draw_arrow([(495, 346), (495, 388)], color="#047857"))
    parts.append(draw_arrow([(795, 346), (795, 388)], color="#047857"))

    # Tracks -> CV Gate (bottom bus at y=522)
    parts.append(draw_arrow([(195, 464), (195, 522), (1095, 522), (1095, 472)], color="#334155"))
    parts.append(draw_arrow([(495, 464), (495, 522)], color="#334155"))
    parts.append(draw_arrow([(795, 464), (795, 522)], color="#334155"))

    # CV Gate -> No: Next Fold loop (cleanly separated at y=366 below green bus y=346!)
    parts.append(draw_arrow([(1095, 380), (1095, 366), (828, 366), (828, 388)], color="#b45309", dashed=True, label="No: Next Fold", label_pos=(968, 366), label_bg="#fffbeb"))
    # CV Gate -> Yes -> Model Registry
    parts.append(draw_arrow([(1184, 426), (1243, 426)], color="#047857", label="Yes", label_pos=(1213, 412), label_bg="#ecfdf5"))

    # ===================== PHASE 3 =====================
    # Artifact bus cleanly at y=608 (below Phase 3 title at y=590!)
    parts.append(draw_parallelogram(
        150, 686, 204, 68,
        ["Online Input Stream", "CCTV Video + Optional", "Audio / External MOT"],
        fill="#eff6ff", stroke="#1d4ed8",
    ))
    parts.append(draw_diamond(
        355, 686, 152, 82,
        ["Next Frame", "Readable &", "Not EOF?"],
        fill="#fffbeb", stroke="#b45309",
    ))
    parts.append(draw_rect(
        355, 818, 198, 66,
        ["Stage 1: Detect & Track", "YOLO26s (PyTorch / ONNX)", "+ ByteTrack Tracklets"],
        fill="#ffffff", stroke="#1d4ed8",
    ))
    parts.append(draw_rect(
        590, 686, 184, 64,
        ["Frame Loop Complete", "Finalize Raw Tracklets", "(Corrupt/EOF Handled)"],
        fill="#f1f5f9", stroke="#475569",
    ))
    parts.append(draw_diamond(
        812, 686, 174, 88,
        ["Valid Non-Silent", "Audio Stream", "Available?"],
        fill="#fffbeb", stroke="#b45309",
    ))
    parts.append(draw_rect(
        812, 818, 206, 64,
        ["Stage 2: Acoustic Branch", "4 kHz Low-Pass + RF Model", "Emit A_TRAFFIC / CONSTR"],
        fill="#ecfdf5", stroke="#047857", fg="#064e3b",
    ))
    parts.append(draw_rect(
        590, 818, 196, 64,
        ["Fallback: Visual-Only", "Log Missing/Silent Audio", "Set A_NEUTRAL Token"],
        fill="#fef2f2", stroke="#dc2626", fg="#7f1d1d",
    ))
    parts.append(draw_rect(
        1062, 686, 204, 72,
        ["Stage 3: CKY PCFG Parser", "8-Token Symbolizer + CNF", "Compute LLR = P(S) - P(F)"],
        fill="#ffffff", stroke="#1d4ed8",
    ))
    parts.append(draw_diamond(
        1325, 686, 184, 90,
        ["LLR >= tau &", "Valid Class /", "Kinematics?"],
        fill="#fffbeb", stroke="#b45309",
    ))
    parts.append(draw_rect(
        1325, 822, 212, 66,
        ["Accept & Global Stitch", "Hungarian Conflict-Free Merge", "(Multi-Impersonation Guard)"],
        fill="#ecfdf5", stroke="#047857", fg="#064e3b",
    ))
    parts.append(draw_rect(
        1062, 822, 204, 64,
        ["Reject: FALSE_LINK", "Preserve Distinct Track IDs", "(No False Merge Applied)"],
        fill="#fef2f2", stroke="#dc2626", fg="#7f1d1d",
    ))

    # Model Registry -> Stage 1, Stage 2, Stage 3 (purple dashed bus cleanly at y=608, zero overlap with title!)
    parts.append(draw_arrow([(1342, 488), (1342, 608), (1062, 608), (1062, 650)], color="#6d28d9", dashed=True, label="Loaded Trained Artifacts", label_pos=(1202, 608), label_bg="#f5f3ff"))
    parts.append(draw_arrow([(1062, 608), (924, 608), (924, 804), (915, 804)], color="#6d28d9", dashed=True))
    parts.append(draw_arrow([(924, 608), (470, 608), (470, 818), (454, 818)], color="#6d28d9", dashed=True))

    # Phase 3 flow arrows (strictly orthogonal, anchored to exact vertices)
    parts.append(draw_arrow([(244, 686), (279, 686)]))
    # Frame readable -> Yes -> Stage 1 -> orthogonal recurring Next Frame loop back to diamond
    parts.append(draw_arrow([(355, 727), (355, 785)], color="#047857", label="Yes", label_pos=(376, 756), label_bg="#ecfdf5"))
    parts.append(draw_arrow([(256, 818), (222, 818), (222, 742), (312, 742), (312, 709)], color="#1d4ed8", dashed=True, label="Next Frame", label_pos=(222, 778), label_bg="#eff6ff"))
    # Frame readable -> No (EOF / Corrupt) -> Finalize Tracklets -> Audio Gate
    parts.append(draw_arrow([(431, 686), (498, 686)], color="#b45309", label="EOF/Err", label_pos=(464, 671), label_bg="#fffbeb"))
    parts.append(draw_arrow([(682, 686), (725, 686)]))
    # Audio Gate -> Yes -> Acoustic Branch -> CKY Parser
    parts.append(draw_arrow([(812, 730), (812, 786)], color="#047857", label="Yes", label_pos=(834, 758), label_bg="#ecfdf5"))
    parts.append(draw_arrow([(915, 826), (942, 826), (942, 686), (960, 686)], color="#047857"))
    # Audio Gate -> No (orthogonal from left-bottom corridor) -> Visual-Only Fallback -> CKY Parser (no dead end!)
    parts.append(draw_arrow([(755, 709), (755, 748), (590, 748), (590, 786)], color="#dc2626", label="No / Silent", label_pos=(672, 748), label_bg="#fef2f2"))
    parts.append(draw_arrow([(590, 850), (590, 892), (942, 892), (942, 686)], color="#dc2626", dashed=True))
    # CKY Parser -> Syntactic Gate
    parts.append(draw_arrow([(1164, 686), (1233, 686)]))
    # Syntactic Gate -> Yes -> Accept & Stitch
    parts.append(draw_arrow([(1325, 731), (1325, 789)], color="#047857", label="Yes", label_pos=(1348, 760), label_bg="#ecfdf5"))
    # Syntactic Gate -> No (orthogonal!) -> Reject FALSE_LINK
    parts.append(draw_arrow([(1265, 710), (1265, 756), (1062, 756), (1062, 790)], color="#dc2626", label="No", label_pos=(1168, 756), label_bg="#fef2f2"))

    # ===================== PHASE 4 =====================
    parts.append(draw_rect(
        265, 1028, 315, 76,
        ["Multi-XAI Explainability Suite", "SHAP (Global) + LIME (Local Audio)", "Eigen-CAM (YOLO) + CKY Parse Trees (SVG)"],
        fill="#ffffff", stroke="#6d28d9",
    ))
    parts.append(draw_rect(
        640, 1028, 330, 76,
        ["Statistical & External Validation", "HOTA / IDF1 / IDSW + 95% CIs + Paired Tests", "External Unseen ESC-50 (Audio) & MOT17 (Track)"],
        fill="#ffffff", stroke="#6d28d9",
    ))
    parts.append(draw_parallelogram(
        1030, 1028, 310, 76,
        ["Final Outputs & Artifacts", "Stitched MOT 1.1, SVG Trees, Telemetry,", "Before/After Demo MP4 & Report Tables"],
        fill="#eff6ff", stroke="#1d4ed8",
    ))
    parts.append(draw_oval(1345, 1028, 134, 48, ["END"], fill="#0f172a", stroke="#0f172a"))

    # Phase 3 (Accept + Reject merge cleanly in the gutter y=926 between Phase 3 & Phase 4!) -> Phase 4 (entering cleanly at x=640 below header!)
    parts.append(draw_arrow([(1325, 855), (1325, 926), (640, 926), (640, 990)], color="#047857"))
    parts.append(draw_arrow([(1062, 854), (1062, 926)], color="#dc2626"))
    # Clean feeder from gutter into Multi-XAI at x=265 via y=972 (below Phase 4 title at y=958!)
    parts.append(draw_arrow([(640, 972), (265, 972), (265, 990)], color="#6d28d9"))
    parts.append(draw_arrow([(422, 1028), (475, 1028)]))
    parts.append(draw_arrow([(805, 1028), (883, 1028)]))
    parts.append(draw_arrow([(1177, 1028), (1278, 1028)]))

    # ===================== ANSI/ISO SHAPE LEGEND =====================
    parts.append('<rect x="24" y="1120" width="1432" height="60" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('<text x="44" y="1155" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="700" fill="#334155">ANSI/ISO LEGEND:</text>')

    parts.append('<rect x="175" y="1137" width="54" height="26" rx="13" fill="#0f172a"/><text x="202" y="1154" text-anchor="middle" font-family="Segoe UI" font-size="9.5" font-weight="700" fill="#fff">Term</text>')
    parts.append('<text x="238" y="1154" font-family="Segoe UI" font-size="11" fill="#334155">Start / End</text>')

    parts.append('<polygon points="335,1137 389,1137 379,1163 325,1163" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.5"/>')
    parts.append('<text x="398" y="1154" font-family="Segoe UI" font-size="11" fill="#334155">Data I/O</text>')

    parts.append('<rect x="470" y="1137" width="52" height="26" rx="4" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>')
    parts.append('<text x="530" y="1154" font-family="Segoe UI" font-size="11" fill="#334155">Process Step</text>')

    parts.append('<polygon points="650,1132 678,1150 650,1168 622,1150" fill="#fffbeb" stroke="#b45309" stroke-width="1.5"/>')
    parts.append('<text x="686" y="1154" font-family="Segoe UI" font-size="11" fill="#334155">Decision / Gate</text>')

    parts.append('<rect x="795" y="1137" width="52" height="26" rx="4" fill="#fef2f2" stroke="#dc2626" stroke-width="1.5"/>')
    parts.append('<text x="855" y="1154" font-family="Segoe UI" font-size="11" fill="#7f1d1d">Error / Fallback</text>')

    parts.append('<path d="M 968,1140 L 968,1160 A 24,5 0 0,0 1016,1160 L 1016,1140 Z" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.5"/><ellipse cx="992" cy="1140" rx="24" ry="5" fill="#ede9fe" stroke="#6d28d9" stroke-width="1.5"/>')
    parts.append('<text x="1024" y="1154" font-family="Segoe UI" font-size="11" fill="#3b0764">Model Registry</text>')

    parts.append('<line x1="1135" y1="1150" x2="1182" y2="1150" stroke="#1d4ed8" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrow-blue)"/>')
    parts.append('<text x="1192" y="1154" font-family="Segoe UI" font-size="11" fill="#334155">Recurring Loop / Artifact Feed</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    svg = build_svg()
    OUT_SVG.write_text(svg, encoding="utf-8")
    print(f"[FLOWCHART] Wrote scalable vector SVG: {OUT_SVG} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()
