"""MOT 1.1 reading/writing, tracklet extraction, and CVAT export/import utilities."""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Exact 17 cleaned Dhaka vehicle classes (0-indexed for YOLO, 1-indexed for MOT 1.1 / CVAT)
DHAKA_17_CLASSES: List[str] = [
    "Bicycle",
    "Bus",
    "Bhotbhoti",
    "Car",
    "CNG",
    "Easybike",
    "Leguna",
    "Motorbike",
    "MPV",
    "Pedestrian",
    "Pickup",
    "PowerTiller",
    "Rickshaw",
    "ShoppingVan",
    "Truck",
    "Van",
    "Wheelbarrow",
]


@dataclass
class Detection:
    """Single MOT 1.1 bounding-box observation."""

    frame: int          # 1-indexed frame number
    track_id: int       # 1-indexed track ID
    x: float            # left (pixels)
    y: float            # top (pixels)
    w: float            # width (pixels)
    h: float            # height (pixels)
    conf: float = 1.0
    class_id: int = 1   # 1-indexed class ID in MOT 1.1
    visibility: float = 1.0

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    @property
    def class_name(self) -> str:
        idx = self.class_id - 1
        if 0 <= idx < len(DHAKA_17_CLASSES):
            return DHAKA_17_CLASSES[idx]
        return f"class_{self.class_id}"

    def to_mot_line(self) -> str:
        return (
            f"{self.frame},{self.track_id},{self.x:.2f},{self.y:.2f},"
            f"{self.w:.2f},{self.h:.2f},{self.conf:.4f},{self.class_id},{self.visibility:.2f}"
        )


def bbox_iou(a: Detection, b: Detection) -> float:
    """Compute axis-aligned IoU between two Detection boxes."""
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class Tracklet:
    """Contiguous sequence of detections sharing a tracker ID."""

    track_id: int
    detections: List[Detection] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.detections.sort(key=lambda d: d.frame)

    @property
    def start_frame(self) -> int:
        return self.detections[0].frame

    @property
    def end_frame(self) -> int:
        return self.detections[-1].frame

    @property
    def length(self) -> int:
        return len(self.detections)

    @property
    def dominant_class_id(self) -> int:
        counts: Dict[int, int] = {}
        for d in self.detections:
            counts[d.class_id] = counts.get(d.class_id, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]

    @property
    def dominant_class_name(self) -> str:
        idx = self.dominant_class_id - 1
        if 0 <= idx < len(DHAKA_17_CLASSES):
            return DHAKA_17_CLASSES[idx]
        return f"class_{self.dominant_class_id}"

    def tail_velocity(self, k: int = 5) -> Tuple[float, float]:
        """Average (vx, vy) in pixels/frame over the final k observations."""
        obs = self.detections[-min(len(self.detections), max(k, 2)) :]
        if len(obs) < 2:
            return (0.0, 0.0)
        dt = obs[-1].frame - obs[0].frame
        if dt <= 0:
            return (0.0, 0.0)
        return ((obs[-1].cx - obs[0].cx) / dt, (obs[-1].cy - obs[0].cy) / dt)

    def head_velocity(self, k: int = 5) -> Tuple[float, float]:
        """Average (vx, vy) in pixels/frame over the initial k observations."""
        obs = self.detections[: min(len(self.detections), max(k, 2))]
        if len(obs) < 2:
            return (0.0, 0.0)
        dt = obs[-1].frame - obs[0].frame
        if dt <= 0:
            return (0.0, 0.0)
        return ((obs[-1].cx - obs[0].cx) / dt, (obs[-1].cy - obs[0].cy) / dt)

    def tail_speed(self, k: int = 5) -> float:
        vx, vy = self.tail_velocity(k)
        return math.hypot(vx, vy)

    def head_speed(self, k: int = 5) -> float:
        vx, vy = self.head_velocity(k)
        return math.hypot(vx, vy)

    def tail_box(self) -> Detection:
        return self.detections[-1]

    def head_box(self) -> Detection:
        return self.detections[0]


def read_mot_txt(path: Path) -> List[Detection]:
    """Read a standard MOT 1.1 CSV file (gt.txt or tracker predictions)."""
    dets: List[Detection] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        frame = int(float(parts[0]))
        tid = int(float(parts[1]))
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        conf = float(parts[6]) if len(parts) > 6 and parts[6] else 1.0
        cid = int(float(parts[7])) if len(parts) > 7 and parts[7] else 1
        vis = float(parts[8]) if len(parts) > 8 and parts[8] else 1.0
        dets.append(Detection(frame, tid, x, y, w, h, conf, cid, vis))
    dets.sort(key=lambda d: (d.frame, d.track_id))
    return dets


def write_mot_txt(detections: Sequence[Detection], path: Path) -> Path:
    """Write detections in MOT 1.1 CSV format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(detections, key=lambda d: (d.frame, d.track_id))
    out.write_text("\n".join(d.to_mot_line() for d in ordered) + ("\n" if ordered else ""), encoding="utf-8")
    return out


def extract_tracklets(detections: Sequence[Detection], min_len: int = 1) -> List[Tracklet]:
    """Group detections by track_id into sorted Tracklet objects."""
    by_id: Dict[int, List[Detection]] = {}
    for d in detections:
        by_id.setdefault(d.track_id, []).append(d)
    tracklets = [Tracklet(tid, obs) for tid, obs in by_id.items() if len(obs) >= min_len]
    tracklets.sort(key=lambda t: (t.start_frame, t.track_id))
    return tracklets


def apply_id_mapping(
    detections: Sequence[Detection],
    id_map: Dict[int, int],
    interpolate_gaps: bool = False,
) -> List[Detection]:
    """Remap track IDs after stitching, optionally linearly interpolating occluded boxes."""
    remapped: List[Detection] = []
    for d in detections:
        new_id = id_map.get(d.track_id, d.track_id)
        remapped.append(
            Detection(
                frame=d.frame,
                track_id=new_id,
                x=d.x,
                y=d.y,
                w=d.w,
                h=d.h,
                conf=d.conf,
                class_id=d.class_id,
                visibility=d.visibility,
            )
        )

    if not interpolate_gaps:
        remapped.sort(key=lambda d: (d.frame, d.track_id))
        return remapped

    by_id: Dict[int, Dict[int, Detection]] = {}
    for d in remapped:
        # Keep highest-confidence detection if two merged tracklets overlap on 1 frame
        prev = by_id.setdefault(d.track_id, {}).get(d.frame)
        if prev is None or d.conf > prev.conf:
            by_id[d.track_id][d.frame] = d

    final: List[Detection] = []
    for tid, fdict in by_id.items():
        frames = sorted(fdict.keys())
        for idx, f in enumerate(frames):
            cur = fdict[f]
            final.append(cur)
            if idx + 1 < len(frames):
                nxt = fdict[frames[idx + 1]]
                gap = nxt.frame - cur.frame
                if 1 < gap <= 120:
                    for step in range(1, gap):
                        alpha = step / float(gap)
                        final.append(
                            Detection(
                                frame=cur.frame + step,
                                track_id=tid,
                                x=cur.x + alpha * (nxt.x - cur.x),
                                y=cur.y + alpha * (nxt.y - cur.y),
                                w=cur.w + alpha * (nxt.w - cur.w),
                                h=cur.h + alpha * (nxt.h - cur.h),
                                conf=round(0.5 * (cur.conf + nxt.conf), 4),
                                class_id=cur.class_id,
                                visibility=0.0,  # marks occluded interpolated frame
                            )
                        )
    final.sort(key=lambda d: (d.frame, d.track_id))
    return final


def export_cvat_mot11_zip(
    detections: Sequence[Detection],
    zip_path: Path,
    seq_name: str,
    fps: float = 10.0,
    seq_length: Optional[int] = None,
    img_width: int = 1920,
    img_height: int = 1080,
    class_names: Sequence[str] = DHAKA_17_CLASSES,
) -> Path:
    """
    Export MOT 1.1 draft annotations as a ready-to-import CVAT .zip archive.

    CVAT 'MOT 1.1' import expects:
      - gt/labels.txt (one label name per line, 1-indexed)
      - gt/gt.txt     (frame,id,x,y,w,h,conf,class_id,visibility)
      - seqinfo.ini   (sequence metadata)
    """
    zpath = Path(zip_path)
    zpath.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(detections, key=lambda d: (d.frame, d.track_id))
    total_frames = seq_length or (max((d.frame for d in ordered), default=1))

    gt_content = "\n".join(d.to_mot_line() for d in ordered) + ("\n" if ordered else "")
    labels_content = "\n".join(class_names) + "\n"
    seqinfo_content = (
        "[Sequence]\n"
        f"name={seq_name}\n"
        "imDir=img1\n"
        f"frameRate={int(round(fps))}\n"
        f"seqLength={total_frames}\n"
        f"imWidth={img_width}\n"
        f"imHeight={img_height}\n"
        "imExt=.jpg\n"
    )

    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("gt/labels.txt", labels_content)
        zf.writestr("gt/gt.txt", gt_content)
        zf.writestr("seqinfo.ini", seqinfo_content)
    return zpath
