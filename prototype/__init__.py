"""CSE713 Multimodal PCFG Tracklet-Stitching Prototype Package."""

from .mot_io import (
    DHAKA_17_CLASSES,
    Detection,
    Tracklet,
    extract_tracklets,
    read_mot_txt,
    write_mot_txt,
    export_cvat_mot11_zip,
)
from .symbolizer import (
    CONFUSABLE_GROUPS,
    AcousticEvent,
    AudioTimeline,
    MultimodalSymbolizer,
)
from .pcfg_stitcher import (
    ParseNode,
    StitchCandidate,
    MultimodalPCFGStitcher,
    render_parse_tree_ascii,
    render_parse_tree_svg,
)
from .baselines import (
    KalmanStitcher,
    MarkovStitcher,
    NGramStitcher,
    HMMStitcher,
)
from .mot_metrics import evaluate_mot, compare_trackers_table

__all__ = [
    "DHAKA_17_CLASSES",
    "Detection",
    "Tracklet",
    "extract_tracklets",
    "read_mot_txt",
    "write_mot_txt",
    "export_cvat_mot11_zip",
    "CONFUSABLE_GROUPS",
    "AcousticEvent",
    "AudioTimeline",
    "MultimodalSymbolizer",
    "ParseNode",
    "StitchCandidate",
    "MultimodalPCFGStitcher",
    "render_parse_tree_ascii",
    "render_parse_tree_svg",
    "KalmanStitcher",
    "MarkovStitcher",
    "NGramStitcher",
    "HMMStitcher",
    "evaluate_mot",
    "compare_trackers_table",
]
