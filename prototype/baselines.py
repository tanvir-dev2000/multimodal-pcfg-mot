"""
Baseline Tracklet Stitchers for CSE713 Checklist Comparison:
  1. KalmanStitcher  — constant-velocity linear kinematic extrapolation + Hungarian matching
  2. MarkovStitcher  — 1st-order flat Markov transition model (no hierarchical occlusion nesting or audio)
  3. NGramStitcher   — trigram sequence model over visual tokens (no hierarchical structure or audio)
  4. HMMStitcher     — 3-state Hidden Markov Model (TRANSIT / QUEUED / FALSE) via Viterbi decoding
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from .mot_io import Detection, Tracklet, apply_id_mapping, extract_tracklets
from .pcfg_stitcher import hungarian_min_cost
from .symbolizer import AudioTimeline, MultimodalSymbolizer, class_compatibility


def _solve_bipartite_stitch(
    detections: Sequence[Detection],
    tracklets: List[Tracklet],
    pair_scores: Dict[Tuple[int, int], float],
    interpolate_gaps: bool = False,
) -> Tuple[List[Detection], int, Dict[int, int]]:
    """Shared conflict-free Hungarian resolver for fair baseline comparisons."""
    if not pair_scores:
        return list(detections), 0, {}
    n = len(tracklets)
    BIG = 1e6
    cost = [[BIG for _ in range(n)] for _ in range(n)]
    for (i, j), sc in pair_scores.items():
        cost[i][j] = -sc
    aug = [row + [0.0 if c == r else BIG for c in range(n)] for r, row in enumerate(cost)]
    matches = hungarian_min_cost(aug)

    parent: Dict[int, int] = {}

    def find_root(tid: int) -> int:
        while parent.get(tid, tid) != tid:
            tid = parent[tid]
        return tid

    n_stitched = 0
    for i, j in sorted([(i, j) for (i, j) in matches if j < n and (i, j) in pair_scores], key=lambda ij: tracklets[ij[0]].end_frame):
        rp = find_root(tracklets[i].track_id)
        rq = find_root(tracklets[j].track_id)
        if rp != rq:
            parent[rq] = rp
            n_stitched += 1

    id_map = {t.track_id: find_root(t.track_id) for t in tracklets}
    return apply_id_mapping(detections, id_map, interpolate_gaps=interpolate_gaps), n_stitched, id_map


class KalmanStitcher:
    """
    Baseline 1: Constant-Velocity Linear Extrapolation (Kalman-style) + Exact Class Gate.
    No hierarchical occlusion modeling, no EDA class-confusion handling, no acoustic context.
    """

    def __init__(self, fps: float = 10.0, max_gap_sec: float = 3.0, max_norm_err: float = 1.15):
        self.fps = fps
        self.max_gap_frames = max(2, int(round(max_gap_sec * fps)))
        self.max_norm_err = max_norm_err

    def stitch(
        self,
        detections: Sequence[Detection],
        audio_timeline: Optional[AudioTimeline] = None,
        interpolate_gaps: bool = False,
    ) -> Tuple[List[Detection], int, Dict[int, int]]:
        tracklets = extract_tracklets(detections, min_len=2)
        pair_scores: Dict[Tuple[int, int], float] = {}
        for i, pre in enumerate(tracklets):
            tail = pre.tail_box()
            vx, vy = pre.tail_velocity(5)
            diag = max(math.hypot(tail.w, tail.h), 25.0)
            for j, post in enumerate(tracklets):
                if i == j:
                    continue
                gap = post.start_frame - pre.end_frame
                if gap <= 0 or gap > self.max_gap_frames:
                    continue
                # Strict class equality (fails on Car <-> MPV confusion)
                if pre.dominant_class_name != post.dominant_class_name:
                    continue
                head = post.head_box()
                pred_x = tail.cx + vx * gap
                pred_y = tail.cy + vy * gap
                err = math.hypot(head.cx - pred_x, head.cy - pred_y)
                norm_err = err / (diag * (0.9 + 0.18 * gap / max(self.fps, 1.0)))
                if norm_err <= self.max_norm_err:
                    pair_scores[(i, j)] = self.max_norm_err - norm_err + 0.05
        return _solve_bipartite_stitch(detections, tracklets, pair_scores, interpolate_gaps)


class MarkovStitcher:
    """
    Baseline 2: 1st-Order Flat Markov Chain over visual tokens (ignores audio & long-range nesting).
    Scores P_pos(t_0) * prod P_pos(t_k | t_{k-1}) vs. P_neg.
    """

    def __init__(self, fps: float = 10.0, max_gap_sec: float = 4.0, llr_threshold: float = 0.8):
        self.fps = fps
        self.max_gap_frames = max(2, int(round(max_gap_sec * fps)))
        self.llr_threshold = llr_threshold
        self.symbolizer = MultimodalSymbolizer(fps=fps)
        # Positive vs negative unigram/adjacent-transition log-odds on visual-only tokens [0,1,2,4,5,6,7]
        self.pos_w = {
            "G_SHORT": 0.45, "G_MED": 0.15, "G_LONG": -0.65,
            "K_TIGHT": 1.10, "K_MODERATE": 0.25, "K_LOOSE": -0.75, "K_IMPLAUSIBLE": -2.20,
            "D_ALIGNED": 0.85, "D_TURN": -0.15, "D_OPPOSITE": -1.80,
            "S_MATCH": 0.55, "S_SHIFT": -0.10, "S_MISMATCH": -1.30,
            "C_EXACT": 0.90, "C_CONFUSABLE": 0.10, "C_MISMATCH": -2.50,
        }
        self.bi_bonus = {
            ("M_FAST", "G_SHORT"): 0.35,
            ("M_MED", "G_SHORT"): 0.25,
            ("K_TIGHT", "D_ALIGNED"): 0.40,
            ("S_MATCH", "C_EXACT"): 0.35,
        }

    def stitch(
        self,
        detections: Sequence[Detection],
        audio_timeline: Optional[AudioTimeline] = None,
        interpolate_gaps: bool = False,
    ) -> Tuple[List[Detection], int, Dict[int, int]]:
        tracklets = extract_tracklets(detections, min_len=2)
        by_frame: Dict[int, List[Detection]] = {}
        for d in detections:
            by_frame.setdefault(d.frame, []).append(d)
        pair_scores: Dict[Tuple[int, int], float] = {}
        for i, pre in enumerate(tracklets):
            for j, post in enumerate(tracklets):
                if i == j:
                    continue
                gap = post.start_frame - pre.end_frame
                if gap <= 0 or gap > self.max_gap_frames:
                    continue
                toks, diag = self.symbolizer.symbolize_pair(pre, post, audio_timeline=None, all_detections_by_frame=by_frame, use_audio=False)
                vis = [toks[0], toks[1], toks[2], toks[4], toks[5], toks[6], toks[7]]
                sc = sum(self.pos_w.get(t, 0.0) for t in vis)
                for a, b in zip(vis, vis[1:]):
                    sc += self.bi_bonus.get((a, b), 0.0)
                if sc >= self.llr_threshold and vis[-1] != "C_MISMATCH":
                    pair_scores[(i, j)] = sc - 0.15 * diag["norm_err"]
        return _solve_bipartite_stitch(detections, tracklets, pair_scores, interpolate_gaps)


class NGramStitcher:
    """
    Baseline 3: Trigram (3-gram) Flat Sequence Model over visual tokens (no audio, no hierarchical tree).
    Captures local 3-token patterns such as (K_TIGHT, D_ALIGNED, S_MATCH) but cannot link
    distant pre-occlusion motion (token 0) with post-occlusion class/kinematics (tokens 4-7).
    """

    def __init__(self, fps: float = 10.0, max_gap_sec: float = 4.5, score_threshold: float = 0.85):
        self.fps = fps
        self.max_gap_frames = max(2, int(round(max_gap_sec * fps)))
        self.score_threshold = score_threshold
        self.markov = MarkovStitcher(fps=fps, max_gap_sec=max_gap_sec, llr_threshold=-99.0)
        self.tri_bonus = {
            ("M_FAST", "G_SHORT", "OCC_POLE"): 0.50,
            ("M_MED", "G_SHORT", "OCC_VEHICLE"): 0.35,
            ("M_SLOW", "G_MED", "OCC_CONGESTION"): 0.35,
            ("K_TIGHT", "D_ALIGNED", "S_MATCH"): 0.65,
            ("K_MODERATE", "D_ALIGNED", "S_MATCH"): 0.30,
            ("D_ALIGNED", "S_MATCH", "C_EXACT"): 0.55,
            ("D_ALIGNED", "S_MATCH", "C_CONFUSABLE"): 0.25,
        }

    def stitch(
        self,
        detections: Sequence[Detection],
        audio_timeline: Optional[AudioTimeline] = None,
        interpolate_gaps: bool = False,
    ) -> Tuple[List[Detection], int, Dict[int, int]]:
        tracklets = extract_tracklets(detections, min_len=2)
        by_frame: Dict[int, List[Detection]] = {}
        for d in detections:
            by_frame.setdefault(d.frame, []).append(d)
        pair_scores: Dict[Tuple[int, int], float] = {}
        for i, pre in enumerate(tracklets):
            for j, post in enumerate(tracklets):
                if i == j:
                    continue
                gap = post.start_frame - pre.end_frame
                if gap <= 0 or gap > self.max_gap_frames:
                    continue
                toks, diag = self.markov.symbolizer.symbolize_pair(pre, post, audio_timeline=None, all_detections_by_frame=by_frame, use_audio=False)
                vis = [toks[0], toks[1], toks[2], toks[4], toks[5], toks[6], toks[7]]
                sc = sum(self.markov.pos_w.get(t, 0.0) for t in vis) * 0.85
                for a, b, c in zip(vis, vis[1:], vis[2:]):
                    sc += self.tri_bonus.get((a, b, c), 0.0)
                if sc >= self.score_threshold and vis[-1] != "C_MISMATCH":
                    pair_scores[(i, j)] = sc - 0.15 * diag["norm_err"]
        return _solve_bipartite_stitch(detections, tracklets, pair_scores, interpolate_gaps)


class HMMStitcher:
    """
    Baseline 4: 3-State Hidden Markov Model (states: TRANSIT, QUEUED, FALSE_LINK)
    with explicit Viterbi decoding over visual observation tokens (no audio context).
    """

    STATES = ("TRANSIT", "QUEUED", "FALSE")

    def __init__(self, fps: float = 10.0, max_gap_sec: float = 5.0, llr_threshold: float = 0.70):
        self.fps = fps
        self.max_gap_frames = max(2, int(round(max_gap_sec * fps)))
        self.llr_threshold = llr_threshold
        self.symbolizer = MultimodalSymbolizer(fps=fps)
        self.init_p = {"TRANSIT": 0.34, "QUEUED": 0.26, "FALSE": 0.40}
        # Sticky self-transitions enforce coherent regime, while flat HMM cannot branch hierarchically
        self.trans = {
            "TRANSIT": {"TRANSIT": 0.88, "QUEUED": 0.06, "FALSE": 0.06},
            "QUEUED": {"TRANSIT": 0.06, "QUEUED": 0.88, "FALSE": 0.06},
            "FALSE": {"TRANSIT": 0.05, "QUEUED": 0.05, "FALSE": 0.90},
        }
        self.emit = {
            "TRANSIT": {
                "M_FAST": 0.42, "M_MED": 0.38, "M_SLOW": 0.15, "M_STOP": 0.05,
                "G_SHORT": 0.58, "G_MED": 0.34, "G_LONG": 0.08,
                "OCC_POLE": 0.48, "OCC_VEHICLE": 0.35, "OCC_DET_DROP": 0.13, "OCC_CONGESTION": 0.04,
                "K_TIGHT": 0.62, "K_MODERATE": 0.29, "K_LOOSE": 0.07, "K_IMPLAUSIBLE": 0.02,
                "D_ALIGNED": 0.78, "D_TURN": 0.19, "D_OPPOSITE": 0.03,
                "S_MATCH": 0.74, "S_SHIFT": 0.22, "S_MISMATCH": 0.04,
                "C_EXACT": 0.76, "C_CONFUSABLE": 0.21, "C_MISMATCH": 0.03,
            },
            "QUEUED": {
                "M_FAST": 0.05, "M_MED": 0.15, "M_SLOW": 0.40, "M_STOP": 0.40,
                "G_SHORT": 0.18, "G_MED": 0.42, "G_LONG": 0.40,
                "OCC_POLE": 0.10, "OCC_VEHICLE": 0.38, "OCC_DET_DROP": 0.08, "OCC_CONGESTION": 0.44,
                "K_TIGHT": 0.40, "K_MODERATE": 0.42, "K_LOOSE": 0.15, "K_IMPLAUSIBLE": 0.03,
                "D_ALIGNED": 0.66, "D_TURN": 0.28, "D_OPPOSITE": 0.06,
                "S_MATCH": 0.72, "S_SHIFT": 0.23, "S_MISMATCH": 0.05,
                "C_EXACT": 0.75, "C_CONFUSABLE": 0.22, "C_MISMATCH": 0.03,
            },
            "FALSE": {
                "M_FAST": 0.25, "M_MED": 0.25, "M_SLOW": 0.25, "M_STOP": 0.25,
                "G_SHORT": 0.25, "G_MED": 0.35, "G_LONG": 0.40,
                "OCC_POLE": 0.25, "OCC_VEHICLE": 0.25, "OCC_DET_DROP": 0.25, "OCC_CONGESTION": 0.25,
                "K_TIGHT": 0.08, "K_MODERATE": 0.18, "K_LOOSE": 0.32, "K_IMPLAUSIBLE": 0.42,
                "D_ALIGNED": 0.24, "D_TURN": 0.30, "D_OPPOSITE": 0.46,
                "S_MATCH": 0.26, "S_SHIFT": 0.34, "S_MISMATCH": 0.40,
                "C_EXACT": 0.18, "C_CONFUSABLE": 0.18, "C_MISMATCH": 0.64,
            },
        }

    def _viterbi_llr(self, vis_tokens: Sequence[str]) -> float:
        # Viterbi score constrained to valid stitch states {TRANSIT, QUEUED} vs FALSE
        def run_subset(allowed: Tuple[str, ...]) -> float:
            dp = {s: math.log(self.init_p[s]) + math.log(self.emit[s].get(vis_tokens[0], 0.05)) for s in allowed}
            for tok in vis_tokens[1:]:
                nxt = {}
                for s in allowed:
                    best_prev = max(dp[ps] + math.log(self.trans[ps][s]) for ps in allowed)
                    nxt[s] = best_prev + math.log(self.emit[s].get(tok, 0.05))
                dp = nxt
            return max(dp.values())

        return run_subset(("TRANSIT", "QUEUED")) - run_subset(("FALSE",))

    def stitch(
        self,
        detections: Sequence[Detection],
        audio_timeline: Optional[AudioTimeline] = None,
        interpolate_gaps: bool = False,
    ) -> Tuple[List[Detection], int, Dict[int, int]]:
        tracklets = extract_tracklets(detections, min_len=2)
        by_frame: Dict[int, List[Detection]] = {}
        for d in detections:
            by_frame.setdefault(d.frame, []).append(d)
        pair_scores: Dict[Tuple[int, int], float] = {}
        for i, pre in enumerate(tracklets):
            for j, post in enumerate(tracklets):
                if i == j:
                    continue
                gap = post.start_frame - pre.end_frame
                if gap <= 0 or gap > self.max_gap_frames:
                    continue
                toks, diag = self.symbolizer.symbolize_pair(pre, post, audio_timeline=None, all_detections_by_frame=by_frame, use_audio=False)
                vis = [toks[0], toks[1], toks[2], toks[4], toks[5], toks[6], toks[7]]
                llr = self._viterbi_llr(vis)
                if llr >= self.llr_threshold and vis[-1] != "C_MISMATCH":
                    pair_scores[(i, j)] = llr - 0.16 * diag["norm_err"]
        return _solve_bipartite_stitch(detections, tracklets, pair_scores, interpolate_gaps)
