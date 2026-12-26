"""
Standard Multi-Object Tracking (MOT) Evaluation Suite (Pure Python, TrackEval-consistent).

Computes:
  - MOTA (Multi-Object Tracking Accuracy), FP, FN, IDSW (ID Switches), Frag (Fragmentations)
  - IDF1, IDP, IDR via optimal global bipartite ID alignment (Hungarian algorithm)
  - HOTA = sqrt(DetA * AssA) averaged across 19 IoU thresholds (0.05 .. 0.95)
  - Same-Class Multi-Impersonation IDSW breakdown
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from .mot_io import Detection, bbox_iou
from .pcfg_stitcher import hungarian_min_cost


def _match_frame(
    gt_boxes: List[Detection],
    pr_boxes: List[Detection],
    iou_thresh: float,
) -> Tuple[List[Tuple[int, int]], int, int]:
    """Optimal per-frame bipartite matching at IoU >= iou_thresh."""
    ng, np_ = len(gt_boxes), len(pr_boxes)
    if ng == 0 or np_ == 0:
        return [], np_, ng
    BIG = 1e6
    cost = [[BIG for _ in range(np_)] for _ in range(ng)]
    for i, g in enumerate(gt_boxes):
        for j, p in enumerate(pr_boxes):
            iou = bbox_iou(g, p)
            if iou >= iou_thresh:
                cost[i][j] = 1.0 - iou
    aug = [row + [10.0 if c == r else BIG for c in range(ng)] for r, row in enumerate(cost)]
    raw_pairs = hungarian_min_cost(aug)
    matches = [(i, j) for (i, j) in raw_pairs if j < np_ and cost[i][j] < 1.0]
    tp = len(matches)
    fp = np_ - tp
    fn = ng - tp
    return matches, fp, fn


def _hota_at_alpha(
    gt_by_frame: Dict[int, List[Detection]],
    pr_by_frame: Dict[int, List[Detection]],
    all_frames: List[int],
    alpha: float,
) -> Tuple[float, float, float]:
    """Compute (HOTA, DetA, AssA) at single IoU threshold alpha."""
    tp_total = 0
    fp_total = 0
    fn_total = 0
    pair_tpa: Dict[Tuple[int, int], int] = {}
    gt_counts: Dict[int, int] = {}
    pr_counts: Dict[int, int] = {}

    for f in all_frames:
        g_list = gt_by_frame.get(f, [])
        p_list = pr_by_frame.get(f, [])
        for g in g_list:
            gt_counts[g.track_id] = gt_counts.get(g.track_id, 0) + 1
        for p in p_list:
            pr_counts[p.track_id] = pr_counts.get(p.track_id, 0) + 1

        matches, fp, fn = _match_frame(g_list, p_list, alpha)
        tp_total += len(matches)
        fp_total += fp
        fn_total += fn
        for gi, pj in matches:
            key = (g_list[gi].track_id, p_list[pj].track_id)
            pair_tpa[key] = pair_tpa.get(key, 0) + 1

    det_denom = tp_total + fp_total + fn_total
    det_a = tp_total / det_denom if det_denom > 0 else 0.0

    if tp_total == 0:
        return 0.0, det_a, 0.0

    # Association accuracy A(c) averaged over all true-positive matches
    ass_sum = 0.0
    for (gid, pid), tpa in pair_tpa.items():
        fna = gt_counts[gid] - tpa
        fpa = pr_counts[pid] - tpa
        denom = tpa + fna + fpa
        a_c = tpa / denom if denom > 0 else 0.0
        ass_sum += tpa * a_c
    ass_a = ass_sum / tp_total
    hota = math.sqrt(max(0.0, det_a * ass_a))
    return hota, det_a, ass_a


def evaluate_mot(
    gt_detections: Sequence[Detection],
    pred_detections: Sequence[Detection],
    iou_thresh: float = 0.50,
    compute_hota: bool = True,
) -> Dict[str, float]:
    """Evaluate predictions against MOT ground truth returning HOTA, IDF1, MOTA, IDSW, Frag."""
    gt_by_frame: Dict[int, List[Detection]] = {}
    pr_by_frame: Dict[int, List[Detection]] = {}
    for d in gt_detections:
        gt_by_frame.setdefault(d.frame, []).append(d)
    for d in pred_detections:
        pr_by_frame.setdefault(d.frame, []).append(d)
    all_frames = sorted(set(gt_by_frame.keys()) | set(pr_by_frame.keys()))

    tp_tot = 0
    fp_tot = 0
    fn_tot = 0
    idsw = 0
    same_class_idsw = 0
    frag = 0

    last_matched_pred: Dict[int, Tuple[int, int]] = {}  # gt_id -> (pred_id, class_id)
    was_tracked: Dict[int, bool] = {}
    pair_overlap: Dict[Tuple[int, int], int] = {}
    gt_len: Dict[int, int] = {}
    pr_len: Dict[int, int] = {}

    for f in all_frames:
        g_list = gt_by_frame.get(f, [])
        p_list = pr_by_frame.get(f, [])
        for g in g_list:
            gt_len[g.track_id] = gt_len.get(g.track_id, 0) + 1
        for p in p_list:
            pr_len[p.track_id] = pr_len.get(p.track_id, 0) + 1

        matches, fp, fn = _match_frame(g_list, p_list, iou_thresh)
        tp_tot += len(matches)
        fp_tot += fp
        fn_tot += fn

        matched_gids = set()
        for gi, pj in matches:
            g = g_list[gi]
            p = p_list[pj]
            matched_gids.add(g.track_id)
            pair_overlap[(g.track_id, p.track_id)] = pair_overlap.get((g.track_id, p.track_id), 0) + 1

            prev = last_matched_pred.get(g.track_id)
            if prev is not None and prev[0] != p.track_id:
                idsw += 1
                if prev[1] == p.class_id:
                    same_class_idsw += 1
            if g.track_id in was_tracked and not was_tracked[g.track_id]:
                frag += 1
            last_matched_pred[g.track_id] = (p.track_id, p.class_id)
            was_tracked[g.track_id] = True

        for g in g_list:
            if g.track_id not in matched_gids and g.track_id in was_tracked:
                was_tracked[g.track_id] = False

    n_gt = sum(gt_len.values())
    n_pr = sum(pr_len.values())
    mota = 1.0 - (fp_tot + fn_tot + idsw) / max(n_gt, 1)

    # Optimal global ID alignment for IDF1 / IDP / IDR
    g_ids = sorted(gt_len.keys())
    p_ids = sorted(pr_len.keys())
    if g_ids and p_ids:
        cost_id = [[0.0 for _ in range(len(p_ids))] for _ in range(len(g_ids))]
        for r, gid in enumerate(g_ids):
            for c, pid in enumerate(p_ids):
                cost_id[r][c] = -float(pair_overlap.get((gid, pid), 0))
        id_matches = hungarian_min_cost(cost_id)
        idtp = sum(pair_overlap.get((g_ids[r], p_ids[c]), 0) for r, c in id_matches)
    else:
        idtp = 0

    idp = idtp / max(n_pr, 1)
    idr = idtp / max(n_gt, 1)
    idf1 = (2.0 * idtp) / max(n_gt + n_pr, 1)

    if compute_hota:
        alphas = [round(0.05 * k, 2) for k in range(1, 20)]
        h_vals, d_vals, a_vals = [], [], []
        for a in alphas:
            h, d, s = _hota_at_alpha(gt_by_frame, pr_by_frame, all_frames, a)
            h_vals.append(h)
            d_vals.append(d)
            a_vals.append(s)
        hota = sum(h_vals) / len(h_vals)
        deta = sum(d_vals) / len(d_vals)
        assa = sum(a_vals) / len(a_vals)
    else:
        hota = deta = assa = 0.0

    return {
        "HOTA": round(hota * 100.0, 2),
        "DetA": round(deta * 100.0, 2),
        "AssA": round(assa * 100.0, 2),
        "IDF1": round(idf1 * 100.0, 2),
        "MOTA": round(mota * 100.0, 2),
        "IDP": round(idp * 100.0, 2),
        "IDR": round(idr * 100.0, 2),
        "IDSW": int(idsw),
        "SameClass_IDSW": int(same_class_idsw),
        "Frag": int(frag),
        "TP": int(tp_tot),
        "FP": int(fp_tot),
        "FN": int(fn_tot),
        "Unique_Pred_IDs": len(p_ids),
        "Unique_GT_IDs": len(g_ids),
    }


def compare_trackers_table(results_by_method: Dict[str, Dict[str, float]]) -> str:
    """Format a clean Markdown comparison table across tracking/stitching methods."""
    headers = ["Method", "HOTA", "AssA", "IDF1", "MOTA", "IDSW", "SameCls_IDSW", "Frag", "Pred_IDs"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results_by_method.items():
        lines.append(
            f"| {name} | {m['HOTA']:.2f} | {m['AssA']:.2f} | {m['IDF1']:.2f} | {m['MOTA']:.2f} | "
            f"{m['IDSW']} | {m['SameClass_IDSW']} | {m['Frag']} | {m['Unique_Pred_IDs']} |"
        )
    return "\n".join(lines)
