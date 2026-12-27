"""
Compile human-verified MOT 1.1 ground-truth files (`gt.txt`) and verified CVAT 1.1 zips
from the user's exported `*_verified_merges.json` files and raw Dhaka YOLO26s + ByteTrack drafts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prototype.mot_io import (
    apply_id_mapping,
    export_cvat_mot11_zip,
    read_mot_txt,
    write_mot_txt,
)


def build_all_verified_gt(
    drafts_dir: Path,
    merges_dir: Path,
    out_gt_dir: Path,
) -> List[Dict]:
    out_gt_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for mf in sorted(merges_dir.glob("*_verified_merges.json")):
        payload = json.loads(mf.read_text(encoding="utf-8"))
        seq = payload["sequence"]
        raw_path = drafts_dir / seq / f"{seq}_bytetrack_raw.txt"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing raw MOT file for {seq}: {raw_path}")

        raw_dets = read_mot_txt(raw_path)
        raw_ids = sorted({d.track_id for d in raw_dets})

        # Union-Find over human-verified same_vehicle=True pairs with disjoint-frame guard
        # (MOT 1.1 ground truth forbids two boxes sharing the same track_id on the same frame)
        parent: Dict[int, int] = {tid: tid for tid in raw_ids}
        group_frames: Dict[int, set] = {tid: set() for tid in raw_ids}
        for d in raw_dets:
            group_frames[d.track_id].add(d.frame)

        def find(x: int) -> int:
            while parent.get(x, x) != x:
                parent[x] = parent.get(parent[x], parent[x])
                x = parent[x]
            return x

        verified_true = []
        verified_false = []
        skipped_overlap = 0
        for p in payload.get("pairs", []):
            pre_id = int(p["pre_id"])
            post_id = int(p["post_id"])
            if p.get("same_vehicle"):
                ra, rb = find(pre_id), find(post_id)
                if ra != rb:
                    if group_frames[ra].isdisjoint(group_frames[rb]):
                        lo, hi = min(ra, rb), max(ra, rb)
                        parent[hi] = lo
                        group_frames[lo] |= group_frames[hi]
                        verified_true.append((pre_id, post_id))
                    else:
                        skipped_overlap += 1
            else:
                verified_false.append((pre_id, post_id))

        id_map = {tid: find(tid) for tid in raw_ids}
        gt_dets = apply_id_mapping(raw_dets, id_map, interpolate_gaps=False)
        gt_ids = sorted({d.track_id for d in gt_dets})

        seq_out = out_gt_dir / seq
        seq_out.mkdir(parents=True, exist_ok=True)
        gt_txt = write_mot_txt(gt_dets, seq_out / "gt.txt")
        gt_zip = export_cvat_mot11_zip(
            detections=gt_dets,
            zip_path=seq_out / f"{seq}_verified_cvat_mot11.zip",
            seq_name=seq,
            fps=10.0,
        )

        rec = {
            "sequence": seq,
            "camera": "ch095" if seq.startswith("part_") else seq.split("_")[0],
            "boxes": len(gt_dets),
            "raw_unique_ids": len(raw_ids),
            "verified_gt_ids": len(gt_ids),
            "id_merges_applied": len(raw_ids) - len(gt_ids),
            "reviewed_pairs": len(payload.get("pairs", [])),
            "verified_same_pairs": len(verified_true),
            "verified_diff_pairs": len(verified_false),
            "gt_txt": str(gt_txt),
            "cvat_zip": str(gt_zip),
        }
        summary.append(rec)
        print(
            f"[VERIFIED GT] {seq} ({rec['camera']}): {rec['boxes']:,} boxes | "
            f"IDs {rec['raw_unique_ids']} -> {rec['verified_gt_ids']} "
            f"({rec['verified_same_pairs']} verified same, {rec['verified_diff_pairs']} rejected)"
        )

    (out_gt_dir / "verified_gt_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    build_all_verified_gt(
        drafts_dir=ROOT_DIR / "prototype_outputs" / "cvat_drafts",
        merges_dir=ROOT_DIR / "prototype_outputs" / "verified_merges",
        out_gt_dir=ROOT_DIR / "prototype_outputs" / "cvat_verified_gt",
    )
