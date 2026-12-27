"""
Multimodal Probabilistic Context-Free Grammar (PCFG) Tracklet Stitcher.

Implements:
  1. Genuine Chomsky Normal Form (CNF) PCFG with bottom-up CKY Viterbi chart parsing.
  2. Competing syntactic hypotheses: TRACK_STITCH (3 occlusion regimes) vs. FALSE_LINK.
  3. Maximum-Likelihood (MLE) rule-probability estimation from CVAT MOT ground truth.
  4. Exact Hungarian (Kuhn-Munkres) global assignment to resolve same-class "multi impersonation".
  5. Syntactic XAI: ASCII and publication-grade vector SVG parse-tree rendering.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .mot_io import Detection, Tracklet, apply_id_mapping, extract_tracklets
from .symbolizer import AudioTimeline, MultimodalSymbolizer

NEG_INF = -1e18


@dataclass
class ParseNode:
    """Node in a CKY Viterbi derivation parse tree."""

    symbol: str
    log_prob: float
    left: Optional["ParseNode"] = None
    right: Optional["ParseNode"] = None
    terminal: Optional[str] = None

    @property
    def is_leaf(self) -> bool:
        return self.terminal is not None


@dataclass
class StitchCandidate:
    """Scored candidate link between pre-occlusion and post-occlusion tracklets."""

    pre_id: int
    post_id: int
    pre_class: str
    post_class: str
    gap_frames: int
    gap_sec: float
    tokens: List[str]
    log_prob_stitch: float
    log_prob_false: float
    llr: float                  # log P(TRACK_STITCH) - log P(FALSE_LINK)
    composite_score: float      # LLR adjusted gently by normalized kinematic residual
    regime: str                 # EP_TRANSIT | EP_CONGESTED | EP_FLICKER | REJECTED
    parse_tree: Optional[ParseNode]
    diagnostics: Dict[str, float] = field(default_factory=dict)
    is_same_class_impersonation_risk: bool = False


class CNFGrammar:
    """
    Probabilistic Context-Free Grammar in Chomsky Normal Form (CNF):
      - Binary rules:  A -> B C   with probability P(B C | A)
      - Unary rules:   A -> tok   with probability P(tok | A)
    """

    def __init__(
        self,
        binary_rules: Dict[Tuple[str, str], List[Tuple[str, float]]],
        unary_rules: Dict[str, List[Tuple[str, float]]],
    ):
        self.binary_rules = binary_rules  # (B, C) -> [(A, prob), ...]
        self.unary_rules = unary_rules    # tok    -> [(A, prob), ...]
        self._normalize()

    def _normalize(self) -> None:
        """Ensure probabilities sum to 1.0 for every left-hand-side non-terminal."""
        lhs_totals: Dict[str, float] = {}
        for _, entries in self.binary_rules.items():
            for lhs, prob in entries:
                lhs_totals[lhs] = lhs_totals.get(lhs, 0.0) + prob
        for _, entries in self.unary_rules.items():
            for lhs, prob in entries:
                lhs_totals[lhs] = lhs_totals.get(lhs, 0.0) + prob

        for rhs, entries in self.binary_rules.items():
            self.binary_rules[rhs] = [
                (lhs, max(prob, 1e-9) / max(lhs_totals.get(lhs, 1.0), 1e-9))
                for lhs, prob in entries
            ]
        for tok, entries in self.unary_rules.items():
            self.unary_rules[tok] = [
                (lhs, max(prob, 1e-9) / max(lhs_totals.get(lhs, 1.0), 1e-9))
                for lhs, prob in entries
            ]

    def cky_parse(self, tokens: Sequence[str], target_root: str) -> Tuple[float, Optional[ParseNode]]:
        """
        Bottom-up Viterbi CKY parser returning (best_log_prob, best_parse_tree)
        deriving `tokens` from `target_root`.
        """
        n = len(tokens)
        if n == 0:
            return NEG_INF, None

        # chart[i][j] maps non-terminal A -> ParseNode covering tokens[i:j]
        chart: List[List[Dict[str, ParseNode]]] = [[{} for _ in range(n + 1)] for _ in range(n)]

        # Base case: span length 1 (lexical / pre-terminal rules A -> token)
        for i, tok in enumerate(tokens):
            for lhs, prob in self.unary_rules.get(tok, []):
                lp = math.log(max(prob, 1e-12))
                prev = chart[i][i + 1].get(lhs)
                if prev is None or lp > prev.log_prob:
                    chart[i][i + 1][lhs] = ParseNode(symbol=lhs, log_prob=lp, terminal=tok)

        # Inductive step: spans of length 2..n
        for span in range(2, n + 1):
            for i in range(0, n - span + 1):
                j = i + span
                cell = chart[i][j]
                for k in range(i + 1, j):
                    left_cell = chart[i][k]
                    right_cell = chart[k][j]
                    if not left_cell or not right_cell:
                        continue
                    for b_sym, b_node in left_cell.items():
                        for c_sym, c_node in right_cell.items():
                            rules = self.binary_rules.get((b_sym, c_sym))
                            if not rules:
                                continue
                            for a_sym, prob in rules:
                                lp = math.log(max(prob, 1e-12)) + b_node.log_prob + c_node.log_prob
                                prev = cell.get(a_sym)
                                if prev is None or lp > prev.log_prob:
                                    cell[a_sym] = ParseNode(
                                        symbol=a_sym,
                                        log_prob=lp,
                                        left=b_node,
                                        right=c_node,
                                    )

        root_node = chart[0][n].get(target_root)
        if root_node is None:
            return NEG_INF, None
        return root_node.log_prob, root_node

    def to_dict(self) -> Dict[str, Any]:
        """Serialize CNF grammar rules cleanly to JSON-compatible dict."""
        return {
            "binary_rules": [
                {"lhs": lhs, "rhs": [b, c], "prob": round(float(prob), 8)}
                for (b, c), entries in sorted(self.binary_rules.items())
                for lhs, prob in sorted(entries)
            ],
            "unary_rules": [
                {"lhs": lhs, "terminal": tok, "prob": round(float(prob), 8)}
                for tok, entries in sorted(self.unary_rules.items())
                for lhs, prob in sorted(entries)
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CNFGrammar":
        binary: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}
        unary: Dict[str, List[Tuple[str, float]]] = {}
        for r in data.get("binary_rules", []):
            rhs = tuple(r["rhs"])
            binary.setdefault((rhs[0], rhs[1]), []).append((r["lhs"], float(r["prob"])))
        for r in data.get("unary_rules", []):
            unary.setdefault(r["terminal"], []).append((r["lhs"], float(r["prob"])))
        return cls(binary_rules=binary, unary_rules=unary)


def build_default_multimodal_pcfg() -> CNFGrammar:
    """
    Build the domain-grounded Dhaka Multimodal CNF PCFG covering 8-token pairs:
      [pre_motion, gap_dur, occ_type, audio_ctx, kin_fit, dir_fit, scale_fit, cls_fit]

    Two competing start symbols:
      - TRACK_STITCH: genuine re-identification across an occlusion episode
          (EP_TRANSIT | EP_CONGESTED | EP_FLICKER) + REID evidence
      - FALSE_LINK:   coincidental unrelated fragments (background/null hypothesis)
    """
    unary: Dict[str, List[Tuple[str, float]]] = {}
    binary: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}

    def add_u(lhs: str, tok: str, prob: float) -> None:
        unary.setdefault(tok, []).append((lhs, prob))

    def add_b(lhs: str, b: str, c: str, prob: float) -> None:
        binary.setdefault((b, c), []).append((lhs, prob))

    # --- Pre-occlusion motion pre-terminals ---
    # Flowing traffic (poles / passing buses)
    for tok, p in [("M_FAST", 0.44), ("M_MED", 0.40), ("M_SLOW", 0.13), ("M_STOP", 0.03)]:
        add_u("MOT_FLOW", tok, p)
    # Congested / stop-and-go queue
    for tok, p in [("M_STOP", 0.45), ("M_SLOW", 0.40), ("M_MED", 0.12), ("M_FAST", 0.03)]:
        add_u("MOT_QUEUE", tok, p)
    # Unconstrained motion (flicker / null)
    for tok, p in [("M_FAST", 0.25), ("M_MED", 0.25), ("M_SLOW", 0.25), ("M_STOP", 0.25)]:
        add_u("MOT_ANY", tok, p)

    # --- Occlusion gap duration pre-terminals ---
    for tok, p in [("G_SHORT", 0.56), ("G_MED", 0.36), ("G_LONG", 0.08)]:
        add_u("GAP_TRANSIT", tok, p)
    for tok, p in [("G_LONG", 0.48), ("G_MED", 0.38), ("G_SHORT", 0.14)]:
        add_u("GAP_QUEUE", tok, p)
    for tok, p in [("G_SHORT", 0.84), ("G_MED", 0.13), ("G_LONG", 0.03)]:
        add_u("GAP_BRIEF", tok, p)
    for tok, p in [("G_SHORT", 0.22), ("G_MED", 0.36), ("G_LONG", 0.42)]:
        add_u("GAP_ANY", tok, p)

    # --- Visual occlusion cause pre-terminals ---
    for tok, p in [("OCC_POLE", 0.50), ("OCC_VEHICLE", 0.36), ("OCC_DET_DROP", 0.10), ("OCC_CONGESTION", 0.04)]:
        add_u("OCC_STRUCT", tok, p)
    for tok, p in [("OCC_CONGESTION", 0.48), ("OCC_VEHICLE", 0.38), ("OCC_POLE", 0.08), ("OCC_DET_DROP", 0.06)]:
        add_u("OCC_JAM", tok, p)
    for tok, p in [("OCC_DET_DROP", 0.58), ("OCC_VEHICLE", 0.22), ("OCC_POLE", 0.14), ("OCC_CONGESTION", 0.06)]:
        add_u("OCC_DROP", tok, p)
    for tok, p in [("OCC_POLE", 0.25), ("OCC_VEHICLE", 0.25), ("OCC_CONGESTION", 0.25), ("OCC_DET_DROP", 0.25)]:
        add_u("OCC_ANY", tok, p)

    # --- Acoustic context pre-terminals (from trained Dhaka 4 kHz RandomForest symbolizer) ---
    # Moderate/steady street flow
    for tok, p in [("A_TRAFFIC_MOD", 0.42), ("A_TRAFFIC_HIGH", 0.32), ("A_AMBIENT", 0.16), ("A_CONSTRUCTION", 0.10), ("A_NEUTRAL", 0.25)]:
        add_u("AUD_FLOW", tok, p)
    # Loud Dhaka traffic jam / horn bursts or roadside construction bottleneck -> strongly licenses longer slow occlusions
    for tok, p in [("A_TRAFFIC_HIGH", 0.52), ("A_CONSTRUCTION", 0.24), ("A_TRAFFIC_MOD", 0.18), ("A_AMBIENT", 0.06), ("A_NEUTRAL", 0.25)]:
        add_u("AUD_CONGESTED", tok, p)
    # Quiet/neutral background (short flicker / null)
    for tok, p in [("A_TRAFFIC_HIGH", 0.24), ("A_TRAFFIC_MOD", 0.28), ("A_CONSTRUCTION", 0.20), ("A_AMBIENT", 0.28), ("A_NEUTRAL", 0.25)]:
        add_u("AUD_ANY", tok, p)

    # --- Kinematic residual pre-terminals ---
    for tok, p in [("K_TIGHT", 0.82), ("K_MODERATE", 0.14), ("K_LOOSE", 0.03), ("K_IMPLAUSIBLE", 0.01)]:
        add_u("KIN_STRONG", tok, p)
    # Under Dhaka congestion/stop-go, slightly wider tolerance than transit, but K_TIGHT still dominates
    for tok, p in [("K_TIGHT", 0.72), ("K_MODERATE", 0.22), ("K_LOOSE", 0.05), ("K_IMPLAUSIBLE", 0.01)]:
        add_u("KIN_RELAXED", tok, p)
    # Hard-negative / multi-impersonation distractor kinematics
    for tok, p in [("K_TIGHT", 0.12), ("K_MODERATE", 0.36), ("K_LOOSE", 0.30), ("K_IMPLAUSIBLE", 0.22)]:
        add_u("KIN_NULL", tok, p)

    # --- Direction alignment pre-terminals ---
    for tok, p in [("D_ALIGNED", 0.80), ("D_TURN", 0.18), ("D_OPPOSITE", 0.02)]:
        add_u("DIR_STRONG", tok, p)
    for tok, p in [("D_ALIGNED", 0.66), ("D_TURN", 0.28), ("D_OPPOSITE", 0.06)]:
        add_u("DIR_QUEUE", tok, p)
    for tok, p in [("D_ALIGNED", 0.22), ("D_TURN", 0.30), ("D_OPPOSITE", 0.48)]:
        add_u("DIR_NULL", tok, p)

    # --- Scale consistency pre-terminals ---
    for tok, p in [("S_MATCH", 0.76), ("S_SHIFT", 0.21), ("S_MISMATCH", 0.03)]:
        add_u("SCL_GOOD", tok, p)
    for tok, p in [("S_MATCH", 0.24), ("S_SHIFT", 0.34), ("S_MISMATCH", 0.42)]:
        add_u("SCL_NULL", tok, p)

    # --- Class compatibility pre-terminals (uses EDA Car<->MPV, Bike<->Motorbike confusion groups) ---
    for tok, p in [("C_EXACT", 0.78), ("C_CONFUSABLE", 0.20), ("C_MISMATCH", 0.02)]:
        add_u("CLS_GOOD", tok, p)
    for tok, p in [("C_EXACT", 0.16), ("C_CONFUSABLE", 0.18), ("C_MISMATCH", 0.66)]:
        add_u("CLS_NULL", tok, p)

    # --- Binary Phrase Productions (CNF) ---
    # 1) Pre-occlusion motion + duration
    add_b("PRE_TRANSIT", "MOT_FLOW", "GAP_TRANSIT", 1.0)
    add_b("PRE_QUEUE", "MOT_QUEUE", "GAP_QUEUE", 1.0)
    add_b("PRE_FLICKER", "MOT_ANY", "GAP_BRIEF", 1.0)
    add_b("PRE_NULL", "MOT_ANY", "GAP_ANY", 1.0)

    # 2) Visual occlusion + Dhaka acoustic context
    add_b("CTX_TRANSIT", "OCC_STRUCT", "AUD_FLOW", 1.0)
    add_b("CTX_QUEUE", "OCC_JAM", "AUD_CONGESTED", 1.0)
    add_b("CTX_FLICKER", "OCC_DROP", "AUD_ANY", 1.0)
    add_b("CTX_NULL", "OCC_ANY", "AUD_ANY", 1.0)

    # 3) Full occlusion episode (spans tokens 0..4)
    add_b("EP_TRANSIT", "PRE_TRANSIT", "CTX_TRANSIT", 1.0)
    add_b("EP_CONGESTED", "PRE_QUEUE", "CTX_QUEUE", 1.0)
    add_b("EP_FLICKER", "PRE_FLICKER", "CTX_FLICKER", 1.0)
    add_b("EP_NULL", "PRE_NULL", "CTX_NULL", 1.0)

    # 4) Re-identification evidence (spans tokens 4..8)
    add_b("KIN_PHRASE_STRONG", "KIN_STRONG", "DIR_STRONG", 1.0)
    add_b("KIN_PHRASE_QUEUE", "KIN_RELAXED", "DIR_QUEUE", 1.0)
    add_b("KIN_PHRASE_NULL", "KIN_NULL", "DIR_NULL", 1.0)

    add_b("APP_PHRASE_GOOD", "SCL_GOOD", "CLS_GOOD", 1.0)
    add_b("APP_PHRASE_NULL", "SCL_NULL", "CLS_NULL", 1.0)

    add_b("REID_STRONG", "KIN_PHRASE_STRONG", "APP_PHRASE_GOOD", 1.0)
    add_b("REID_QUEUE", "KIN_PHRASE_QUEUE", "APP_PHRASE_GOOD", 1.0)
    # Null model explicitly includes same-class Multi-Impersonation (good appearance, drifted kinematics)
    add_b("REID_NULL", "KIN_PHRASE_NULL", "APP_PHRASE_NULL", 0.35)
    add_b("REID_NULL", "KIN_PHRASE_NULL", "APP_PHRASE_GOOD", 0.45)
    add_b("REID_NULL", "KIN_PHRASE_STRONG", "APP_PHRASE_NULL", 0.20)

    # 5) Sentence roots (spans tokens 0..8)
    add_b("TRACK_STITCH", "EP_TRANSIT", "REID_STRONG", 0.42)
    add_b("TRACK_STITCH", "EP_CONGESTED", "REID_QUEUE", 0.36)
    add_b("TRACK_STITCH", "EP_FLICKER", "REID_STRONG", 0.22)

    add_b("FALSE_LINK", "EP_NULL", "REID_NULL", 1.0)

    return CNFGrammar(binary_rules=binary, unary_rules=unary)


def hungarian_min_cost(cost_matrix: List[List[float]]) -> List[Tuple[int, int]]:
    """
    Exact Kuhn-Munkres (Hungarian) O(n^3) minimum-cost bipartite assignment in pure Python.
    Handles rectangular matrices cleanly and returns matched (row, col) pairs.
    """
    if not cost_matrix or not cost_matrix[0]:
        return []
    n_rows = len(cost_matrix)
    n_cols = len(cost_matrix[0])
    transposed = False
    if n_rows > n_cols:
        transposed = True
        mat = [[cost_matrix[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
    else:
        mat = [list(row) for row in cost_matrix]

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = mat[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment: List[Tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r, c = p[j] - 1, j - 1
            assignment.append((c, r) if transposed else (r, c))
    assignment.sort()
    return assignment


class MultimodalPCFGStitcher:
    """
    Occlusion-Robust Multimodal PCFG Tracklet Stitcher.

    Set `use_audio=False` for the Visual-Only PCFG ablation study.
    """

    def __init__(
        self,
        fps: float = 10.0,
        max_gap_sec: float = 5.0,
        llr_threshold: float = 0.75,
        use_audio: bool = True,
        static_occluder_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
        grammar: Optional[CNFGrammar] = None,
    ):
        self.fps = fps
        self.max_gap_frames = max(2, int(round(max_gap_sec * fps)))
        self.llr_threshold = llr_threshold
        self.use_audio = use_audio
        self.symbolizer = MultimodalSymbolizer(fps=fps, static_occluder_boxes=static_occluder_boxes)
        self.grammar = grammar or build_default_multimodal_pcfg()

    def score_pair(
        self,
        pre: Tracklet,
        post: Tracklet,
        audio_timeline: Optional[AudioTimeline] = None,
        detections_by_frame: Optional[Dict[int, List[Detection]]] = None,
    ) -> StitchCandidate:
        tokens, diag = self.symbolizer.symbolize_pair(
            pre, post, audio_timeline=audio_timeline, all_detections_by_frame=detections_by_frame, use_audio=self.use_audio
        )
        lp_stitch, tree_stitch = self.grammar.cky_parse(tokens, "TRACK_STITCH")
        lp_false, _ = self.grammar.cky_parse(tokens, "FALSE_LINK")
        llr = lp_stitch - lp_false
        # Gentle tie-breaker from continuous kinematic residual so identical-token multi-impersonation pairs pick the closer kinematics
        composite = llr - 0.18 * diag["norm_err"]
        regime = tree_stitch.left.symbol if (tree_stitch and tree_stitch.left) else "REJECTED"
        return StitchCandidate(
            pre_id=pre.track_id,
            post_id=post.track_id,
            pre_class=pre.dominant_class_name,
            post_class=post.dominant_class_name,
            gap_frames=post.start_frame - pre.end_frame,
            gap_sec=diag["gap_sec"],
            tokens=tokens,
            log_prob_stitch=round(lp_stitch, 4),
            log_prob_false=round(lp_false, 4),
            llr=round(llr, 4),
            composite_score=round(composite, 4),
            regime=regime,
            parse_tree=tree_stitch,
            diagnostics=diag,
        )

    def fit_mle(
        self,
        labeled_pairs: Sequence[Tuple[List[str], bool]],
        alpha: float = 0.5,
        blend: float = 0.65,
    ) -> "MultimodalPCFGStitcher":
        """
        Update lexical (pre-terminal) rule probabilities via full-vocabulary Laplace-smoothed
        MLE on labeled (tokens, is_same_track) pairs extracted strictly from training cameras.
        Updates ALL tokens in each LHS vocabulary (including zero-count tokens) so negative
        evidence (e.g., 0% K_IMPLAUSIBLE in true stitches) is learned cleanly.
        """
        pos_counts: List[Dict[str, float]] = [{} for _ in range(8)]
        neg_counts: List[Dict[str, float]] = [{} for _ in range(8)]
        for toks, is_pos in labeled_pairs:
            if len(toks) != 8:
                continue
            bucket = pos_counts if is_pos else neg_counts
            for idx, tok in enumerate(toks):
                bucket[idx][tok] = bucket[idx].get(tok, 0.0) + 1.0

        # Map each LHS non-terminal to its lexical vocabulary
        lhs_vocab: Dict[str, List[str]] = {}
        for tok, entries in self.grammar.unary_rules.items():
            for lhs, _ in entries:
                lhs_vocab.setdefault(lhs, []).append(tok)

        pos_slot_to_lhs = [
            ("MOT_FLOW", "MOT_QUEUE"),
            ("GAP_TRANSIT", "GAP_QUEUE", "GAP_BRIEF"),
            ("OCC_STRUCT", "OCC_JAM", "OCC_DROP"),
            ("AUD_FLOW", "AUD_CONGESTED"),
            ("KIN_STRONG", "KIN_RELAXED"),
            ("DIR_STRONG", "DIR_QUEUE"),
            ("SCL_GOOD",),
            ("CLS_GOOD",),
        ]
        neg_slot_to_lhs = [
            ("MOT_ANY",),
            ("GAP_ANY",),
            ("OCC_ANY",),
            ("AUD_ANY",),
            ("KIN_NULL",),
            ("DIR_NULL",),
            ("SCL_NULL",),
            ("CLS_NULL",),
        ]

        def _update_slot(lhs_group: Tuple[str, ...], counts: Dict[str, float]) -> None:
            total = sum(counts.values())
            if total <= 0:
                return
            for lhs in lhs_group:
                vocab = lhs_vocab.get(lhs, [])
                if not vocab:
                    continue
                denom = total + alpha * len(vocab)
                for tok in vocab:
                    emp_p = (counts.get(tok, 0.0) + alpha) / denom
                    entries = self.grammar.unary_rules.get(tok, [])
                    self.grammar.unary_rules[tok] = [
                        (l, (1.0 - blend) * prior_p + blend * emp_p) if l == lhs else (l, prior_p)
                        for l, prior_p in entries
                    ]

        for idx in range(8):
            _update_slot(pos_slot_to_lhs[idx], pos_counts[idx])
            _update_slot(neg_slot_to_lhs[idx], neg_counts[idx])
        self.grammar._normalize()
        return self

    def stitch(
        self,
        detections: Sequence[Detection],
        audio_timeline: Optional[AudioTimeline] = None,
        interpolate_gaps: bool = False,
    ) -> Tuple[List[Detection], List[StitchCandidate], Dict[int, int]]:
        """
        Perform global conflict-free Multimodal PCFG tracklet stitching.
        Returns: (stitched_detections, accepted_stitch_candidates, id_mapping)
        """
        tracklets = extract_tracklets(detections, min_len=2)
        if len(tracklets) < 2:
            return list(detections), [], {}

        by_frame: Dict[int, List[Detection]] = {}
        for d in detections:
            by_frame.setdefault(d.frame, []).append(d)

        # Evaluate all temporally valid candidate pairs (pre.end < post.start <= pre.end + max_gap)
        n = len(tracklets)
        cand_map: Dict[Tuple[int, int], StitchCandidate] = {}
        BIG_COST = 1e6
        cost_matrix = [[BIG_COST for _ in range(n)] for _ in range(n)]

        # Track multi-impersonation risk: >=2 valid same-class post candidates for a pre tracklet (or vice versa)
        pre_same_cls_opts: Dict[int, int] = {}
        post_same_cls_opts: Dict[int, int] = {}

        for i, t_pre in enumerate(tracklets):
            for j, t_post in enumerate(tracklets):
                if i == j:
                    continue
                gap = t_post.start_frame - t_pre.end_frame
                if gap <= 0 or gap > self.max_gap_frames:
                    continue
                cand = self.score_pair(t_pre, t_post, audio_timeline=audio_timeline, detections_by_frame=by_frame)
                if cand.llr >= self.llr_threshold and cand.tokens[-1] != "C_MISMATCH" and cand.tokens[4] != "K_IMPLAUSIBLE":
                    cand_map[(i, j)] = cand
                    cost_matrix[i][j] = -cand.composite_score
                    if cand.pre_class == cand.post_class:
                        pre_same_cls_opts[i] = pre_same_cls_opts.get(i, 0) + 1
                        post_same_cls_opts[j] = post_same_cls_opts.get(j, 0) + 1

        if not cand_map:
            return list(detections), [], {}

        # Allow any tracklet to remain unstitched (dummy zero-cost option via augmented matrix)
        # Augment columns with n "no-stitch" columns of cost 0.0 so Hungarian only accepts positive-score links
        aug_cost = [row + [0.0 if c == r else BIG_COST for c in range(n)] for r, row in enumerate(cost_matrix)]
        matches = hungarian_min_cost(aug_cost)

        accepted: List[StitchCandidate] = []
        parent: Dict[int, int] = {}

        def find_root(tid: int) -> int:
            while parent.get(tid, tid) != tid:
                tid = parent[tid]
            return tid

        # Process matches in chronological order to chain multi-occlusion splits cleanly (A -> B -> C)
        ordered_matches = sorted(
            [(i, j) for (i, j) in matches if j < n and (i, j) in cand_map],
            key=lambda ij: tracklets[ij[0]].end_frame,
        )
        for i, j in ordered_matches:
            cand = cand_map[(i, j)]
            if pre_same_cls_opts.get(i, 0) >= 2 or post_same_cls_opts.get(j, 0) >= 2:
                cand.is_same_class_impersonation_risk = True
            root_pre = find_root(cand.pre_id)
            root_post = find_root(cand.post_id)
            if root_pre != root_post:
                parent[root_post] = root_pre
                accepted.append(cand)

        id_map = {t.track_id: find_root(t.track_id) for t in tracklets}
        stitched_dets = apply_id_mapping(detections, id_map, interpolate_gaps=interpolate_gaps)
        return stitched_dets, accepted, id_map

    def save_json(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> Path:
        """Persist calibrated PCFG grammar + operating parameters to JSON."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "model_type": "MultimodalPCFGStitcher",
            "config": {
                "fps": self.fps,
                "max_gap_sec": round(self.max_gap_frames / max(self.fps, 1e-6), 4),
                "llr_threshold": float(self.llr_threshold),
                "use_audio": bool(self.use_audio),
            },
            "grammar": self.grammar.to_dict(),
            "metadata": metadata or {},
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_p

    @classmethod
    def load_json(
        cls,
        path: Path,
        fps: Optional[float] = None,
        max_gap_sec: Optional[float] = None,
        llr_threshold: Optional[float] = None,
        use_audio: Optional[bool] = None,
        static_occluder_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> "MultimodalPCFGStitcher":
        """Load a persisted calibrated PCFG stitcher from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = payload.get("config", {})
        grammar = CNFGrammar.from_dict(payload["grammar"])
        return cls(
            fps=float(fps if fps is not None else cfg.get("fps", 10.0)),
            max_gap_sec=float(max_gap_sec if max_gap_sec is not None else cfg.get("max_gap_sec", 5.0)),
            llr_threshold=float(llr_threshold if llr_threshold is not None else cfg.get("llr_threshold", 0.75)),
            use_audio=bool(use_audio if use_audio is not None else cfg.get("use_audio", True)),
            static_occluder_boxes=static_occluder_boxes,
            grammar=grammar,
        )


# =============================================================================
# SYNTACTIC XAI: PARSE TREE RENDERING (ASCII + PUBLICATION VECTOR SVG)
# =============================================================================
def render_parse_tree_ascii(node: Optional[ParseNode], prefix: str = "", is_last: bool = True, _is_root: bool = True) -> str:
    """Render a CKY derivation parse tree as a clean indented ASCII tree."""
    if node is None:
        return "(no parse)"
    if node.is_leaf:
        label = f"{node.symbol} -> {node.terminal} (lp={node.log_prob:.2f})"
    else:
        label = f"{node.symbol} (lp={node.log_prob:.2f})"
    if _is_root:
        lines = [label]
        child_prefix = ""
    else:
        connector = "`-- " if is_last else "|-- "
        lines = [prefix + connector + label]
        child_prefix = prefix + ("    " if is_last else "|   ")
    children = [c for c in (node.left, node.right) if c is not None]
    for idx, ch in enumerate(children):
        lines.append(render_parse_tree_ascii(ch, child_prefix, idx == len(children) - 1, _is_root=False))
    return "\n".join(lines)


def render_parse_tree_svg(
    cand: StitchCandidate,
    out_svg_path: Optional[Path] = None,
) -> str:
    """
    Render a clean, standalone publication-grade vector SVG diagram of a PCFG derivation tree
    (requires zero external dependencies; opens crisply in browsers, papers, and slides).
    """
    root = cand.parse_tree
    if root is None:
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="80"><text x="20" y="45">No valid parse</text></svg>'
        if out_svg_path:
            Path(out_svg_path).write_text(svg, encoding="utf-8")
        return svg

    # Assign leaf x-indices via in-order traversal and internal nodes at midpoint of children
    positions: Dict[int, Tuple[float, float]] = {}
    nodes_list: List[ParseNode] = []
    edges_list: List[Tuple[int, int]] = []
    leaf_cursor = [0]

    def layout(nd: ParseNode, depth: int) -> Tuple[int, float]:
        nid = len(nodes_list)
        nodes_list.append(nd)
        if nd.is_leaf:
            x = leaf_cursor[0] * 145.0 + 95.0
            leaf_cursor[0] += 1
            y = depth * 78.0 + 78.0
            positions[nid] = (x, y)
            return nid, x
        c_xs = []
        for ch in (nd.left, nd.right):
            if ch is not None:
                cid, cx = layout(ch, depth + 1)
                edges_list.append((nid, cid))
                c_xs.append(cx)
        x = sum(c_xs) / len(c_xs) if c_xs else 95.0
        y = depth * 78.0 + 78.0
        positions[nid] = (x, y)
        return nid, x

    layout(root, 0)
    max_x = max(p[0] for p in positions.values()) + 105.0
    max_y = max(p[1] for p in positions.values()) + 75.0

    def node_color(nd: ParseNode) -> Tuple[str, str]:
        if nd.symbol == "TRACK_STITCH":
            return "#1d4ed8", "#ffffff"
        if nd.symbol.startswith("EP_"):
            return "#047857", "#ffffff"
        if nd.symbol.startswith("REID_"):
            return "#b45309", "#ffffff"
        if nd.symbol.startswith("AUD_") or (nd.terminal and nd.terminal.startswith("A_")):
            return "#7c3aed", "#ffffff"
        if nd.is_leaf:
            return "#f1f5f9", "#0f172a"
        return "#e2e8f0", "#0f172a"

    title = (
        f"Multimodal PCFG Parse Tree: Track {cand.pre_id} ({cand.pre_class}) -> "
        f"Track {cand.post_id} ({cand.post_class}) | Gap={cand.gap_sec:.1f}s | "
        f"LLR=+{cand.llr:.2f} | Regime={cand.regime}"
    )
    if cand.is_same_class_impersonation_risk:
        title += " [Multi-Impersonation Resolved]"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(max_x)}" height="{int(max_y)}" viewBox="0 0 {int(max_x)} {int(max_y)}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{max_x/2:.1f}" y="28" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="bold" fill="#0f172a">{title}</text>',
    ]
    for p_id, c_id in edges_list:
        x1, y1 = positions[p_id]
        x2, y2 = positions[c_id]
        parts.append(f'<line x1="{x1:.1f}" y1="{y1+16:.1f}" x2="{x2:.1f}" y2="{y2-16:.1f}" stroke="#64748b" stroke-width="1.6"/>')

    for nid, nd in enumerate(nodes_list):
        x, y = positions[nid]
        fill, fg = node_color(nd)
        w = max(112, len(nd.symbol) * 7 + 18)
        parts.append(
            f'<rect x="{x-w/2:.1f}" y="{y-16:.1f}" width="{w:.1f}" height="32" rx="6" fill="{fill}" stroke="#334155" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y+4:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="600" fill="{fg}">{nd.symbol}</text>'
        )
        if nd.is_leaf and nd.terminal:
            parts.append(f'<line x1="{x:.1f}" y1="{y+16:.1f}" x2="{x:.1f}" y2="{y+34:.1f}" stroke="#94a3b8" stroke-dasharray="3,2" stroke-width="1.2"/>')
            tw = max(108, len(nd.terminal) * 7 + 16)
            tfill = "#ede9fe" if nd.terminal.startswith("A_") else "#fef3c7"
            parts.append(
                f'<rect x="{x-tw/2:.1f}" y="{y+34:.1f}" width="{tw:.1f}" height="26" rx="4" fill="{tfill}" stroke="#475569" stroke-width="1.0"/>'
            )
            parts.append(
                f'<text x="{x:.1f}" y="{y+51:.1f}" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" font-weight="bold" fill="#0f172a">{nd.terminal}</text>'
            )

    parts.append("</svg>")
    svg = "\n".join(parts)
    if out_svg_path is not None:
        out_p = Path(out_svg_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(svg, encoding="utf-8")
    return svg
