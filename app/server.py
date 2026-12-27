r"""
Local Interactive Web Studio for the CSE713 Multimodal PCFG CCTV Tracking Pipeline.

Zero extra framework dependencies (Python stdlib ThreadingHTTPServer + HTML5/SVG/H.264).
Supports:
  - Native H.264 HTTP Range video streaming (scrubbing, slow-motion, jump-to-occlusion)
  - Live interactive execution of the full YOLO26s + 4 kHz Audio + Calibrated PCFG pipeline
  - Custom video/audio file upload or selection from local Dhaka DMP CCTV clips
  - Live Syntactic XAI vector SVG CKY parse-tree viewer & acoustic timeline visualizer
  - Embedded publication SVG viewer (Flowchart, 4-Fold LOCO-CV, External MOT17, Eigen-CAM)

Run:
  .\.venv_cpu\Scripts\python.exe app/server.py --port 8765
"""

from __future__ import annotations

import argparse
from email.parser import BytesParser
from email.policy import default as email_default
import json
import mimetypes
import re
import sys
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.engine import MultimodalTrackingPipeline, PipelineConfig

PIPELINE_OUT = ROOT_DIR / "pipeline_outputs"
UPLOADS_DIR = PIPELINE_OUT / "_ui_uploads"
INDEX_HTML = Path(__file__).resolve().parent / "index.html"

# Curated catalog of real local Dhaka clips (10 FPS clips + raw DMP videos)
DHAKA_CLIP_PRESETS = [
    {
        "id": "ch093_win5_666s",
        "label": "Dhaka ch093 (Center Pole Occlusion — 25s @ 10 FPS)",
        "video": str(ROOT_DIR / "prototype_outputs/cvat_drafts/ch093_win5_666s/ch093_win5_666s_10fps.mp4"),
        "raw_mot": str(ROOT_DIR / "prototype_outputs/cvat_drafts/ch093_win5_666s/ch093_win5_666s_bytetrack_raw.txt"),
        "gt_mot": str(ROOT_DIR / "prototype_outputs/cvat_verified_gt/ch093_win5_666s/gt.txt"),
        "camera_preset": "ch093",
    },
    {
        "id": "ch093_win4_361s",
        "label": "Dhaka ch093 (Center Pole Window 4 — 25s @ 10 FPS)",
        "video": str(ROOT_DIR / "prototype_outputs/cvat_drafts/ch093_win4_361s/ch093_win4_361s_10fps.mp4"),
        "raw_mot": str(ROOT_DIR / "prototype_outputs/cvat_drafts/ch093_win4_361s/ch093_win4_361s_bytetrack_raw.txt"),
        "gt_mot": str(ROOT_DIR / "prototype_outputs/cvat_verified_gt/ch093_win4_361s/gt.txt"),
        "camera_preset": "ch093",
    },
    {
        "id": "ch092_win3_11s",
        "label": "Dhaka ch092 (Busy Intersection — 25s @ 10 FPS)",
        "video": str(ROOT_DIR / "prototype_outputs/cvat_drafts/ch092_win3_11s/ch092_win3_11s_10fps.mp4"),
        "raw_mot": str(ROOT_DIR / "prototype_outputs/cvat_drafts/ch092_win3_11s/ch092_win3_11s_bytetrack_raw.txt"),
        "gt_mot": str(ROOT_DIR / "prototype_outputs/cvat_verified_gt/ch092_win3_11s/gt.txt"),
        "camera_preset": None,
    },
    {
        "id": "ch091_win1_21s",
        "label": "Dhaka ch091 (Arterial Road — 25s @ 10 FPS)",
        "video": str(ROOT_DIR / "prototype_outputs/cvat_drafts/ch091_win1_21s/ch091_win1_21s_10fps.mp4"),
        "raw_mot": str(ROOT_DIR / "prototype_outputs/cvat_drafts/ch091_win1_21s/ch091_win1_21s_bytetrack_raw.txt"),
        "gt_mot": str(ROOT_DIR / "prototype_outputs/cvat_verified_gt/ch091_win1_21s/gt.txt"),
        "camera_preset": None,
    },
    {
        "id": "part_1",
        "label": "Dhaka ch095 (Yellow-Box Junction — 30s @ 10 FPS)",
        "video": str(ROOT_DIR / "prototype_outputs/cvat_drafts/part_1/part_1_10fps.mp4"),
        "raw_mot": str(ROOT_DIR / "prototype_outputs/cvat_drafts/part_1/part_1_bytetrack_raw.txt"),
        "gt_mot": str(ROOT_DIR / "prototype_outputs/cvat_verified_gt/part_1/gt.txt"),
        "camera_preset": None,
    },
]

AUDIO_PRESETS = {
    "traffic": str(ROOT_DIR / "Audio/NoisySoundBD/traffic"),
    "construction": str(ROOT_DIR / "Audio/NoisySoundBD/construction_industry"),
    "misc": str(ROOT_DIR / "Audio/NoisySoundBD/misc"),
    "silent": None,
}

BENCHMARK_FIGURES = [
    {
        "id": "flowchart",
        "title": "ANSI/ISO 5807 Methodology Flowchart",
        "subtitle": "End-to-end architecture with recurring Cross-Validation (CV) & per-frame tracking loops, explicit error/fallback handling, and zero dead ends",
        "path": str(ROOT_DIR / "docs/figures/fig00_methodology_flowchart.svg"),
    },
    {
        "id": "loco_cv_overall",
        "title": "4-Fold Leave-One-Camera-Out Cross-Validation (LOCO-CV) — Dhaka CCTV Benchmark",
        "subtitle": "Multimodal Probabilistic Context-Free Grammar (PCFG) achieves #1 Identification F1-Score (IDF1 = 94.97%) & #1 Stitch F1 (47.4%), cutting Identity Switches (IDSW) by 46.9%",
        "path": str(ROOT_DIR / "pcfg_benchmark_outputs/figures/fig01_loco_cv_mot_benchmark.svg"),
    },
    {
        "id": "loco_cv_per_cam",
        "title": "Per-Camera Identity Switch (IDSW) Reduction — Dhaka Metropolitan Police (DMP) CCTV",
        "subtitle": "Strongest gains on heavy center-pole occlusion (camera ch093: IDSW cut by 52.4%)",
        "path": str(ROOT_DIR / "pcfg_benchmark_outputs/figures/fig02_loco_cv_per_camera_idsw.svg"),
    },
    {
        "id": "external_mot17",
        "title": "Zero-Shot External Multi-Object Tracking 2017 (MOT17) Benchmark (7 Unseen Sequences)",
        "subtitle": "Dhaka-trained PCFG is the ONLY method to improve Higher Order Tracking Accuracy (HOTA +2.12 pp, p=0.0018) & IDF1 (+4.56 pp, p=0.0013)",
        "path": str(ROOT_DIR / "external_mot17_outputs/figures/fig01_external_mot17_benchmark.svg"),
    },
    {
        "id": "yolo_eigencam",
        "title": "You Only Look Once v26s (YOLO26s) Visual Explainable AI — Eigen-CAM Weather Grid",
        "subtitle": "Layer-22 Principal-Component Class Activation Mapping (Eigen-CAM) saliency across Clear Crowded, Rainy, and Foggy Dhaka test scenes",
        "path": str(ROOT_DIR / "yolo_outputs/figures/fig04_yolo26s_eigencam_xai_grid.svg"),
    },
]

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def _list_runs() -> List[Dict[str, Any]]:
    runs = []
    if not PIPELINE_OUT.exists():
        return runs
    for sub in sorted(PIPELINE_OUT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        rep_p = sub / "pipeline_report.json"
        if not rep_p.exists():
            continue
        try:
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            runs.append({
                "seq_name": rep.get("seq_name", sub.name),
                "folder": sub.name,
                "mode_used": rep.get("mode_used", ""),
                "audio_source": rep.get("audio_source", ""),
                "backend_used": rep.get("backend_used", ""),
                "frames_processed": rep.get("frames_processed", 0),
                "stitches_accepted": rep.get("stitches_accepted", 0),
                "total_ms": rep.get("timings_ms", {}).get("total_ms", 0.0),
                "has_video": bool(rep.get("artifacts", {}).get("side_by_side_web_mp4") or rep.get("artifacts", {}).get("side_by_side_mp4")),
            })
        except Exception:
            continue
    return runs


def _load_run_detail(folder: str) -> Optional[Dict[str, Any]]:
    safe = Path(folder).name
    run_dir = PIPELINE_OUT / safe
    rep_p = run_dir / "pipeline_report.json"
    if not rep_p.exists():
        return None
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    dec_p = run_dir / "stitch_decisions.json"
    decisions = json.loads(dec_p.read_text(encoding="utf-8")) if dec_p.exists() else []

    # Attach clean relative URLs for video & parse trees
    web_mp4 = rep.get("artifacts", {}).get("side_by_side_web_mp4")
    raw_mp4 = rep.get("artifacts", {}).get("side_by_side_mp4")
    video_url = None
    if web_mp4 and Path(web_mp4).exists():
        video_url = f"/api/runs/{safe}/video/{Path(web_mp4).name}"
    elif raw_mp4 and Path(raw_mp4).exists():
        video_url = f"/api/runs/{safe}/video/{Path(raw_mp4).name}"

    # Look up pre_end_frame for click-to-jump timestamp in the video player
    raw_mot = rep.get("artifacts", {}).get("raw_mot_txt")
    track_end_frame: Dict[int, int] = {}
    if raw_mot and Path(raw_mot).exists():
        for line in Path(raw_mot).read_text(encoding="utf-8").splitlines():
            parts = line.split(",")
            if len(parts) >= 2:
                f = int(float(parts[0]))
                tid = int(float(parts[1]))
                if f > track_end_frame.get(tid, 0):
                    track_end_frame[tid] = f

    fps = float(rep.get("effective_fps", 10.0)) or 10.0
    for d in decisions:
        svg_name = Path(d.get("parse_tree_svg", "")).name
        d["svg_url"] = f"/api/runs/{safe}/tree/{svg_name}" if svg_name else None
        end_f = track_end_frame.get(int(d["pre_id"]), 1)
        d["occlusion_start_sec"] = round(max(0.0, (end_f - 5) / fps), 2)

    return {
        "folder": safe,
        "report": rep,
        "decisions": decisions,
        "video_url": video_url,
    }


def _execute_job(job_id: str, params: Dict[str, Any]) -> None:
    def _log(msg: str) -> None:
        with JOBS_LOCK:
            JOBS[job_id]["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    try:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "running"
        _log("Initializing CSE713 Multimodal PCFG Pipeline...")

        preset_id = params.get("clip_preset")
        preset = next((p for p in DHAKA_CLIP_PRESETS if p["id"] == preset_id), None)

        video_path = Path(params["uploaded_video"]) if params.get("uploaded_video") else (Path(preset["video"]) if preset else None)
        if video_path is None or not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        run_mode = params.get("run_mode", "full_onnx")  # full_onnx | full_pytorch | fast_restitch
        raw_mot_path = None
        if run_mode == "fast_restitch" and preset and Path(preset["raw_mot"]).exists():
            raw_mot_path = Path(preset["raw_mot"])
            _log(f"Fast Re-Stitch mode: reusing ByteTrack tracklets from {raw_mot_path.name}")
        else:
            _log(f"Full End-to-End mode ({run_mode}): running YOLO26s + ByteTrack on {video_path.name}...")

        audio_mode = params.get("audio_preset", "traffic")
        use_audio = audio_mode != "silent"
        audio_input: Optional[Path] = None
        if params.get("uploaded_audio"):
            audio_input = Path(params["uploaded_audio"])
            use_audio = True
            _log(f"Audio source: uploaded file {audio_input.name}")
        elif use_audio and AUDIO_PRESETS.get(audio_mode):
            audio_input = Path(AUDIO_PRESETS[audio_mode])
            _log(f"Audio source: Dhaka NoisySoundBD ({audio_mode})")
        else:
            _log("Audio disabled / Silent CCTV mode -> activating calibrated Visual-Only PCFG fallback.")

        gt_mot_path = None
        if preset and params.get("evaluate_gt", True) and Path(preset["gt_mot"]).exists() and not params.get("uploaded_video"):
            gt_mot_path = Path(preset["gt_mot"])

        seq_name = re.sub(r"[^A-Za-z0-9_\-]+", "_", params.get("seq_name") or f"ui_run_{job_id[:6]}")
        cam_preset = params.get("camera_preset") or (preset["camera_preset"] if preset else None)
        if cam_preset == "none":
            cam_preset = None

        llr_val = params.get("llr_threshold")
        llr_override = float(llr_val) if (llr_val not in (None, "", "auto")) else None

        cfg = PipelineConfig(
            video_path=video_path,
            raw_mot_path=raw_mot_path,
            out_dir=PIPELINE_OUT,
            seq_name=seq_name,
            audio_input=audio_input,
            use_audio=use_audio,
            start_sec=float(params.get("start_sec") or 0.0),
            end_sec=float(params["end_sec"]) if params.get("end_sec") not in (None, "") else None,
            target_fps=float(params.get("target_fps") or 10.0),
            conf_threshold=float(params.get("conf") or 0.30),
            device="auto",
            use_onnx=(run_mode == "full_onnx"),
            llr_threshold=llr_override,
            camera_preset=cam_preset,
            render_video=True,
            export_cvat_zip=True,
            gt_mot_path=gt_mot_path,
            run_baselines=bool(gt_mot_path is not None),
        )

        _log("Running Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 (H.264 render + SVG parse trees)...")
        res = MultimodalTrackingPipeline(cfg).run()
        _log(
            f"Completed in {res.timings_ms['total_ms']/1000.0:.1f}s | Mode={res.mode_used} | "
            f"Stitches={res.stitches_accepted} | IDs {res.raw_unique_ids} -> {res.stitched_unique_ids}"
        )
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["result_folder"] = res.seq_name
    except Exception as exc:
        _log(f"ERROR: {exc}")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["traceback"] = traceback.format_exc()


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep terminal clean

    def _send_json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _serve_file(self, path: Path, content_type: Optional[str] = None) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        size = path.stat().st_size
        range_hdr = self.headers.get("Range")

        if range_hdr and range_hdr.startswith("bytes="):
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
            if m:
                start = int(m.group(1)) if m.group(1) else 0
                end = int(m.group(2)) if m.group(2) else size - 1
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with path.open("rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(65536, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
                return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with path.open("rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/" or path == "/index.html":
            self._serve_file(INDEX_HTML, "text/html; charset=utf-8")
            return

        if path == "/api/meta":
            presets = [p for p in DHAKA_CLIP_PRESETS if Path(p["video"]).exists()]
            figs = [
                {"id": f["id"], "title": f["title"], "subtitle": f["subtitle"], "url": f"/api/figures/{f['id']}"}
                for f in BENCHMARK_FIGURES
                if Path(f["path"]).exists()
            ]
            self._send_json({"presets": presets, "runs": _list_runs(), "figures": figs})
            return

        if path == "/api/runs":
            self._send_json({"runs": _list_runs()})
            return

        m_run = re.match(r"^/api/runs/([^/]+)$", path)
        if m_run:
            detail = _load_run_detail(m_run.group(1))
            if detail is None:
                self._send_json({"error": "Run not found"}, status=404)
            else:
                self._send_json(detail)
            return

        m_vid = re.match(r"^/api/runs/([^/]+)/video/([^/]+)$", path)
        if m_vid:
            fp = PIPELINE_OUT / Path(m_vid.group(1)).name / Path(m_vid.group(2)).name
            self._serve_file(fp, "video/mp4")
            return

        m_tree = re.match(r"^/api/runs/([^/]+)/tree/([^/]+)$", path)
        if m_tree:
            fp = PIPELINE_OUT / Path(m_tree.group(1)).name / "parse_trees" / Path(m_tree.group(2)).name
            self._serve_file(fp, "image/svg+xml; charset=utf-8")
            return

        m_fig = re.match(r"^/api/figures/([^/]+)$", path)
        if m_fig:
            fig = next((f for f in BENCHMARK_FIGURES if f["id"] == m_fig.group(1)), None)
            if fig is None:
                self.send_error(HTTPStatus.NOT_FOUND)
            else:
                self._serve_file(Path(fig["path"]), "image/svg+xml; charset=utf-8")
            return

        m_job = re.match(r"^/api/jobs/([^/]+)$", path)
        if m_job:
            with JOBS_LOCK:
                job = JOBS.get(m_job.group(1))
            if job is None:
                self._send_json({"error": "Job not found"}, status=404)
            else:
                self._send_json(job)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        ctype = self.headers.get("Content-Type", "")
        params: Dict[str, Any] = {}
        if ctype.startswith("application/json"):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            params = json.loads(body.decode("utf-8"))
        elif ctype.startswith("multipart/form-data"):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            raw_msg = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + raw_body
            msg = BytesParser(policy=email_default).parsebytes(raw_msg)
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            for part in msg.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if not name:
                    continue
                filename = part.get_filename()
                payload = part.get_payload(decode=True) or b""
                if filename:
                    safe_name = f"{uuid.uuid4().hex[:8]}_{Path(filename).name}"
                    dst = UPLOADS_DIR / safe_name
                    dst.write_bytes(payload)
                    params[f"uploaded_{name}"] = str(dst)
                else:
                    params[name] = payload.decode("utf-8", errors="replace")
        else:
            self._send_json({"error": "Unsupported Content-Type"}, status=400)
            return

        job_id = uuid.uuid4().hex[:10]
        with JOBS_LOCK:
            JOBS[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "logs": [f"[{time.strftime('%H:%M:%S')}] Queued pipeline job {job_id}"],
                "result_folder": None,
                "error": None,
            }
        t = threading.Thread(target=_execute_job, args=(job_id, params), daemon=True)
        t.start()
        self._send_json({"job_id": job_id, "status": "queued"}, status=202)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the CSE713 Multimodal PCFG Interactive Web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    PIPELINE_OUT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"[STUDIO UI] Running at http://{args.host}:{args.port} (Press Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
