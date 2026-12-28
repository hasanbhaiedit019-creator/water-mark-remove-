#!/usr/bin/env python3
"""
Watermark Remover Studio - Zero-Framework Web Server

Runs anywhere Python + OpenCV + Pillow (+ FFmpeg for videos) are installed:
  - Local PC (Windows / macOS / Linux)
  - GitHub Codespaces (auto-forwarded port 8000)
  - Cloud VMs / Hugging Face / Colab

Usage:
  python app.py --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import re
import shutil
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

import watermark_remover as wr

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
TMP_DIR = ROOT_DIR / "tmp_studio"
UPLOAD_DIR = TMP_DIR / "uploads"
RESULT_DIR = TMP_DIR / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# In-memory registry of uploaded media & async jobs
MEDIA_LOCK = threading.Lock()
MEDIA_DB: Dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
JOBS_DB: Dict[str, dict] = {}

MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB safety cap


def _safe_filename(raw_name: str) -> str:
    name = Path(raw_name).name
    name = re.sub(r"[^A-Za-z0-9._\- ]+", "_", name).strip()
    if not name:
        name = "media.bin"
    return name


def _check_lama_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("simple_lama_inpainting") is not None
    except Exception:
        return False


def _decode_mask_data_url(data_url: Optional[str]) -> Optional[np.ndarray]:
    if not data_url:
        return None
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    # Accept either alpha channel or luminance grayscale mask
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
        combined = np.maximum(alpha, np.where(alpha > 0, gray, 0))
    elif img.ndim == 3:
        combined = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        combined = img
    _, binary = cv2.threshold(combined, 10, 255, cv2.THRESH_BINARY)
    return binary


def _encode_mask_png_data_url(mask: np.ndarray) -> str:
    h, w = mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    active = mask > 127
    # OpenCV uses BGRA order: B=90, G=70, R=255, A=200
    rgba[active] = [90, 70, 255, 200]
    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        raise RuntimeError("Could not encode mask overlay PNG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _run_job(job_id: str, media: dict, params: dict) -> None:
    src_path = Path(media["path"])
    out_name = f"{Path(media['orig_name']).stem}_{job_id[:6]}_clean"
    out_ext = ".mp4" if media["type"] == "video" else Path(media["orig_name"]).suffix.lower() or ".png"
    if out_ext not in wr.IMAGE_EXTS and out_ext != ".mp4":
        out_ext = ".png"
    out_path = RESULT_DIR / f"{out_name}{out_ext}"

    def _progress(done: int, total: int, msg: str) -> None:
        with JOBS_LOCK:
            job = JOBS_DB.get(job_id)
            if job:
                job["done"] = int(done)
                job["total"] = max(1, int(total))
                job["progress"] = int(round((done / max(1, total)) * 100))
                job["message"] = msg

    try:
        mask_arr = _decode_mask_data_url(params.get("mask_data_url"))
        raw_boxes = params.get("boxes") or []
        boxes = []
        for b in raw_boxes:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                boxes.append((int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))))

        res = wr.process_media(
            src_path,
            out_path,
            method=str(params.get("method", "hybrid")),
            boxes=boxes or None,
            preset=(params.get("preset") or None),
            mask_array=mask_arr,
            auto_detect=bool(params.get("auto_detect", False)),
            auto_corners_only=not bool(params.get("full_scan", False)),
            sensitivity=float(params.get("sensitivity", 0.55)),
            dilate=int(params.get("dilate", 3)),
            feather=int(params.get("feather", 5)),
            radius=int(params.get("radius", 5)),
            grain_strength=float(params.get("grain", 0.25)),
            temporal_smooth=float(params.get("temporal_smooth", 0.30)),
            crf=int(params.get("crf", 18)),
            quality=int(params.get("quality", 95)),
            progress_cb=_progress,
        )

        with JOBS_LOCK:
            JOBS_DB[job_id].update({
                "status": "done",
                "progress": 100,
                "message": res.get("warning") or "Completed!",
                "output_url": f"/api/result/{urllib.parse.quote(out_path.name)}",
                "output_name": out_path.name,
                "output_type": res.get("type"),
                "warning": res.get("warning"),
                "masked_pixels": res.get("masked_pixels"),
                "method": res.get("method"),
                "size_bytes": out_path.stat().st_size if out_path.exists() else 0,
            })
    except Exception as exc:
        with JOBS_LOCK:
            JOBS_DB[job_id].update({
                "status": "error",
                "progress": 0,
                "message": str(exc),
                "error": str(exc),
            })


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        # Keep console logs concise and clean
        print(f"[Studio] {self.address_string()} - {format % args}")

    def _send_json(self, data: dict, status: int = 200) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_file_with_range(self, file_path: Path, download_name: Optional[str] = None) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json({"error": "File not found"}, 404)
            return

        file_size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ctype = "application/octet-stream"

        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = 200

        if range_header and range_header.startswith("bytes="):
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                s_str, e_str = match.groups()
                if s_str:
                    start = int(s_str)
                if e_str:
                    end = min(file_size - 1, int(e_str))
                if start >= file_size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        if download_name:
            self.send_header("Content-Disposition", f'inline; filename="{_safe_filename(download_name)}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        with file_path.open("rb") as f:
            f.seek(start)
            remaining = length
            chunk_size = 64 * 1024
            while remaining > 0:
                chunk = f.read(min(chunk_size, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            index_file = STATIC_DIR / "index.html"
            if not index_file.exists():
                self._send_json({"error": "static/index.html missing"}, 404)
                return
            self._send_file_with_range(index_file)
            return

        if path == "/api/health":
            self._send_json({
                "ok": True,
                "ffmpeg": shutil.which("ffmpeg") is not None,
                "lama": _check_lama_available(),
                "methods": list(wr.SUPPORTED_METHODS),
            })
            return

        if path == "/api/frame":
            file_id = (qs.get("file_id") or [""])[0]
            t = float((qs.get("t") or ["0"])[0] or 0)
            with MEDIA_LOCK:
                media = MEDIA_DB.get(file_id)
            if not media:
                self._send_json({"error": "Unknown file_id"}, 404)
                return
            try:
                src = Path(media["path"])
                if media["type"] == "video":
                    frame = wr.extract_video_frame(src, t)
                else:
                    frame = wr.read_image_unicode(src, cv2.IMREAD_COLOR)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    raise RuntimeError("Failed to encode preview frame.")
                data = buf.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return

        if path.startswith("/api/job/"):
            job_id = path.split("/api/job/", 1)[1].strip("/")
            with JOBS_LOCK:
                job = JOBS_DB.get(job_id)
                if job is None:
                    self._send_json({"error": "Job not found"}, 404)
                    return
                snapshot = dict(job)
            self._send_json(snapshot)
            return

        if path.startswith("/api/result/"):
            name = urllib.parse.unquote(path.split("/api/result/", 1)[1])
            target = (RESULT_DIR / name).resolve()
            if target.parent != RESULT_DIR.resolve():
                self._send_json({"error": "Invalid path"}, 400)
                return
            self._send_file_with_range(target, download_name=target.name)
            return

        if path.startswith("/api/upload-file/"):
            file_id = path.split("/api/upload-file/", 1)[1].strip("/")
            with MEDIA_LOCK:
                media = MEDIA_DB.get(file_id)
            if not media:
                self._send_json({"error": "File not found"}, 404)
                return
            self._send_file_with_range(Path(media["path"]), download_name=media["orig_name"])
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/upload":
            raw_name = (qs.get("filename") or ["upload.bin"])[0]
            orig_name = _safe_filename(urllib.parse.unquote(raw_name))
            ext = Path(orig_name).suffix.lower()
            if ext not in wr.IMAGE_EXTS and ext not in wr.VIDEO_EXTS:
                self._send_json(
                    {"error": f"Unsupported file type '{ext}'. Upload a photo or video."},
                    400,
                )
                return

            content_length = int(self.headers.get("Content-Length") or 0)
            if content_length <= 0:
                self._send_json({"error": "Empty upload body."}, 400)
                return
            if content_length > MAX_UPLOAD_BYTES:
                self._send_json({"error": "File exceeds 500 MB upload limit."}, 413)
                return

            file_id = uuid.uuid4().hex[:12]
            save_path = UPLOAD_DIR / f"{file_id}{ext}"
            remaining = content_length
            with save_path.open("wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)

            try:
                if wr.is_image(save_path):
                    img = wr.read_image_unicode(save_path, cv2.IMREAD_COLOR)
                    h, w = img.shape[:2]
                    info = {
                        "file_id": file_id,
                        "type": "image",
                        "orig_name": orig_name,
                        "path": str(save_path),
                        "width": w,
                        "height": h,
                        "duration": 0.0,
                        "fps": 0.0,
                        "has_audio": False,
                        "original_url": f"/api/upload-file/{file_id}",
                        "frame_url": f"/api/frame?file_id={file_id}&t=0",
                    }
                else:
                    meta = wr.probe_video(save_path)
                    info = {
                        "file_id": file_id,
                        "type": "video",
                        "orig_name": orig_name,
                        "path": str(save_path),
                        "width": meta["width"],
                        "height": meta["height"],
                        "duration": round(meta["duration"], 3),
                        "fps": round(meta["fps"], 3),
                        "frame_count": meta["frame_count"],
                        "has_audio": meta["has_audio"],
                        "original_url": f"/api/upload-file/{file_id}",
                        "frame_url": f"/api/frame?file_id={file_id}&t=0",
                    }
            except Exception as exc:
                save_path.unlink(missing_ok=True)
                self._send_json({"error": f"Could not inspect media: {exc}"}, 400)
                return

            with MEDIA_LOCK:
                MEDIA_DB[file_id] = info

            public = {k: v for k, v in info.items() if k != "path"}
            self._send_json(public, 200)
            return

        if path == "/api/autodetect":
            try:
                body = self._read_json_body()
                file_id = str(body.get("file_id", ""))
                corners_only = not bool(body.get("full_scan", False))
                sensitivity = float(body.get("sensitivity", 0.55))
                with MEDIA_LOCK:
                    media = MEDIA_DB.get(file_id)
                if not media:
                    self._send_json({"error": "Unknown file_id"}, 404)
                    return

                src = Path(media["path"])
                if media["type"] == "video":
                    mask = wr.auto_detect_video_watermark(
                        src, corners_only=corners_only, sensitivity=sensitivity
                    )
                else:
                    img = wr.read_image_unicode(src, cv2.IMREAD_COLOR)
                    mask = wr.auto_detect_image_watermark(
                        img, corners_only=corners_only, sensitivity=sensitivity
                    )

                px = int(np.count_nonzero(mask))
                data_url = _encode_mask_png_data_url(mask) if px > 0 else ""
                boxes = wr.mask_to_boxes(mask, min_area=12, pad=2) if px > 0 else []
                self._send_json({
                    "ok": True,
                    "masked_pixels": px,
                    "mask_data_url": data_url,
                    "boxes": [list(b) for b in boxes],
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return

        if path == "/api/process":
            try:
                body = self._read_json_body()
                file_id = str(body.get("file_id", ""))
                with MEDIA_LOCK:
                    media = MEDIA_DB.get(file_id)
                if not media:
                    self._send_json({"error": "Unknown file_id"}, 404)
                    return

                job_id = uuid.uuid4().hex[:12]
                with JOBS_LOCK:
                    JOBS_DB[job_id] = {
                        "job_id": job_id,
                        "status": "running",
                        "progress": 0,
                        "done": 0,
                        "total": 1,
                        "message": "Starting...",
                        "created_at": time.time(),
                    }

                t = threading.Thread(target=_run_job, args=(job_id, media, body), daemon=True)
                t.start()
                self._send_json({"job_id": job_id}, 202)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return

        self._send_json({"error": "Not found"}, 404)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Watermark Remover Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (use 0.0.0.0 in Codespaces).")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Watermark Remover Studio running at http://{args.host}:{args.port}")
    print(f"FFmpeg available: {shutil.which('ffmpeg') is not None} | LaMa AI available: {_check_lama_available()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
