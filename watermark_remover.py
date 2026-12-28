#!/usr/bin/env python3
"""
Watermark Remover Studio - Core Photo & Video Engine

Supports:
  - Photos: PNG, JPG, JPEG, WEBP, BMP, TIFF
  - Videos: MP4, MOV, MKV, AVI, WEBM, M4V (preserves original FPS & audio)
  - Methods:
      * hybrid  : Multi-scale Telea + Navier-Stokes + grain match + feather blend (default)
      * telea   : OpenCV Fast Marching inpainting (ROI-accelerated)
      * ns      : OpenCV Navier-Stokes inpainting (ROI-accelerated)
      * delogo  : Ultra-fast FFmpeg delogo filter (video + rectangular boxes)
      * lama    : Optional AI LaMa inpainting (requires `simple-lama-inpainting`)
  - Targeting:
      * Custom pixel or normalized box(es)
      * Corner/position presets (bottom-right, bottom-left, top-right, top-left, etc.)
      * Custom binary mask PNG (white = remove, black = keep)
      * Auto-detection (bright/edge watermark for photos; temporal static logo for videos)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
SUPPORTED_METHODS = ("hybrid", "telea", "ns", "delogo", "lama")
PRESET_NAMES = (
    "bottom-right",
    "bottom-left",
    "top-right",
    "top-left",
    "bottom-center",
    "top-center",
)

Box = Tuple[int, int, int, int]  # (x, y, w, h)
ProgressFn = Callable[[int, int, str], None]

# Optional lazy-loaded LaMa model cache
_LAMA_MODEL = None


# ---------------------------------------------------------------------------
# File / Media Helpers
# ---------------------------------------------------------------------------

def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS


def read_image_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Safely read images with Unicode paths on Windows/Linux/macOS."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def write_image_unicode(path: Path, img: np.ndarray, quality: int = 95) -> None:
    """Safely write images with Unicode paths on Windows/Linux/macOS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    params: List[int] = []
    if ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(max(1, min(100, quality)))]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, int(max(1, min(100, quality)))]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"Could not encode image to {ext}: {path}")
    buf.tofile(str(path))


def ensure_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg was not found on PATH. Install FFmpeg to process videos "
            "(Ubuntu: sudo apt install ffmpeg | macOS: brew install ffmpeg | Windows: winget install Gyan.FFmpeg)."
        )
    return ffmpeg


def probe_video(path: Path) -> dict:
    """Return video metadata dict using ffprobe with OpenCV fallback."""
    info = {
        "width": 0,
        "height": 0,
        "fps": 30.0,
        "frame_count": 0,
        "duration": 0.0,
        "has_audio": False,
        "audio_codec": "",
    }
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            cmd = [
                ffprobe,
                "-v", "error",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                str(path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(res.stdout)
            for stream in data.get("streams", []):
                ctype = stream.get("codec_type")
                if ctype == "video" and info["width"] == 0:
                    info["width"] = int(stream.get("width", 0))
                    info["height"] = int(stream.get("height", 0))
                    fps_raw = stream.get("r_frame_rate") or stream.get("avg_frame_rate") or "30/1"
                    if "/" in fps_raw:
                        num, den = fps_raw.split("/", 1)
                        den_f = float(den)
                        if den_f > 0:
                            info["fps"] = float(num) / den_f
                    else:
                        info["fps"] = float(fps_raw)
                    nb = stream.get("nb_frames")
                    if nb and str(nb).isdigit():
                        info["frame_count"] = int(nb)
                elif ctype == "audio" and not info["has_audio"]:
                    info["has_audio"] = True
                    info["audio_codec"] = str(stream.get("codec_name", ""))
            dur = data.get("format", {}).get("duration")
            if dur:
                info["duration"] = float(dur)
        except Exception:
            pass

    if info["width"] == 0 or info["height"] == 0 or info["frame_count"] == 0:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {path}")
        try:
            if info["width"] == 0:
                info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            if info["height"] == 0:
                info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps_cv = cap.get(cv2.CAP_PROP_FPS)
            if fps_cv and fps_cv > 0 and info["fps"] == 30.0:
                info["fps"] = float(fps_cv)
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fc > 0 and info["frame_count"] == 0:
                info["frame_count"] = fc
            if info["duration"] == 0.0 and info["frame_count"] > 0 and info["fps"] > 0:
                info["duration"] = info["frame_count"] / info["fps"]
        finally:
            cap.release()

    if info["duration"] > 0 and info["frame_count"] == 0 and info["fps"] > 0:
        info["frame_count"] = max(1, int(round(info["duration"] * info["fps"])))
    return info


def extract_video_frame(path: Path, timestamp_sec: float = 0.0) -> np.ndarray:
    """Extract a single BGR frame at timestamp_sec from a video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    try:
        if timestamp_sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Could not decode frame from video: {path}")
        return frame
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Box & Mask Generation
# ---------------------------------------------------------------------------

def clamp_box(box: Box, width: int, height: int) -> Optional[Box]:
    x, y, w, h = (int(round(v)) for v in box)
    x1 = max(0, min(width - 1, x))
    y1 = max(0, min(height - 1, y))
    x2 = max(0, min(width, x + w))
    y2 = max(0, min(height, y + h))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def parse_box_string(text: str, width: int, height: int) -> Box:
    """
    Parse "x,y,w,h" where values can be pixel integers or normalized floats (0..1)
    or percentages ("75%,85%,22%,10%").
    """
    parts = [p.strip() for p in text.replace(" ", "").split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"Invalid box '{text}'. Expected 4 values: x,y,w,h")
    vals: List[float] = []
    has_pct = any(p.endswith("%") for p in parts)
    for p in parts:
        if p.endswith("%"):
            vals.append(float(p[:-1]) / 100.0)
        else:
            vals.append(float(p))
    is_norm = has_pct or all(0.0 <= v <= 1.0 for v in vals)
    if is_norm:
        x = vals[0] * width
        y = vals[1] * height
        w = vals[2] * width
        h = vals[3] * height
    else:
        x, y, w, h = vals
    box = clamp_box((int(round(x)), int(round(y)), int(round(w)), int(round(h))), width, height)
    if box is None:
        raise ValueError(f"Box '{text}' lies outside image dimensions ({width}x{height}).")
    return box


def parse_boxes_spec(spec: Optional[str], width: int, height: int) -> List[Box]:
    if not spec or not spec.strip():
        return []
    boxes: List[Box] = []
    for chunk in spec.replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if chunk:
            boxes.append(parse_box_string(chunk, width, height))
    return boxes


def preset_box(
    preset: str,
    width: int,
    height: int,
    scale_w: float = 0.22,
    scale_h: float = 0.12,
    margin: float = 0.02,
) -> Box:
    preset = preset.lower().strip()
    if preset not in PRESET_NAMES:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(PRESET_NAMES)}")
    bw = max(12, int(round(width * scale_w)))
    bh = max(12, int(round(height * scale_h)))
    mx = int(round(width * margin))
    my = int(round(height * margin))

    if preset == "bottom-right":
        x, y = width - bw - mx, height - bh - my
    elif preset == "bottom-left":
        x, y = mx, height - bh - my
    elif preset == "top-right":
        x, y = width - bw - mx, my
    elif preset == "top-left":
        x, y = mx, my
    elif preset == "bottom-center":
        x, y = (width - bw) // 2, height - bh - my
    else:  # top-center
        x, y = (width - bw) // 2, my

    box = clamp_box((x, y, bw, bh), width, height)
    assert box is not None
    return box


def build_mask_from_boxes(height: int, width: int, boxes: Sequence[Box]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes:
        clamped = clamp_box(box, width, height)
        if clamped is None:
            continue
        x, y, w, h = clamped
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, thickness=-1)
    return mask


def load_mask_file(mask_path: Path, width: int, height: int) -> np.ndarray:
    raw = read_image_unicode(mask_path, cv2.IMREAD_GRAYSCALE)
    if raw.shape[1] != width or raw.shape[0] != height:
        raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST)
    _, binary = cv2.threshold(raw, 127, 255, cv2.THRESH_BINARY)
    return binary


def mask_to_boxes(mask: np.ndarray, min_area: int = 16, pad: int = 4) -> List[Box]:
    h, w = mask.shape[:2]
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8))
    boxes: List[Box] = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT]) - pad
        y = int(stats[i, cv2.CC_STAT_TOP]) - pad
        bw = int(stats[i, cv2.CC_STAT_WIDTH]) + pad * 2
        bh = int(stats[i, cv2.CC_STAT_HEIGHT]) + pad * 2
        clamped = clamp_box((x, y, bw, bh), w, h)
        if clamped is not None:
            boxes.append(clamped)
    return boxes


# ---------------------------------------------------------------------------
# Auto-Detection Helpers
# ---------------------------------------------------------------------------

def auto_detect_image_watermark(
    img: np.ndarray,
    corners_only: bool = True,
    sensitivity: float = 0.55,
) -> np.ndarray:
    """
    Heuristic detector for bright/semi-transparent text or logo watermarks.
    Works best in corner regions with uniform or semi-uniform backgrounds.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Local background via large median-like Gaussian blur
    ksize = max(15, int(min(w, h) * 0.04) | 1)
    bg = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    bright_diff = gray - bg

    # Edge strength highlights sharp watermark text/logos
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    # Normalize sensitivity (0..1 -> threshold factor)
    sens = float(max(0.1, min(0.95, sensitivity)))
    bright_thr = 38.0 - sens * 22.0   # ~17..36
    dark_thr = 42.0 - sens * 22.0
    grad_thr = 48.0 - sens * 26.0

    # Candidate mask: noticeably brighter/darker than local bg AND has edge contrast nearby
    tone_mask = ((bright_diff > bright_thr) | (bright_diff < -dark_thr)).astype(np.uint8) * 255
    edge_mask = (grad > grad_thr).astype(np.uint8) * 255
    edge_dil = cv2.dilate(edge_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    raw = cv2.bitwise_and(tone_mask, edge_dil)

    # Restrict search to corner bands if requested (avoids removing bright sky/faces in center)
    if corners_only:
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        cw = int(w * 0.28)
        ch = int(h * 0.16)
        cv2.rectangle(roi_mask, (0, 0), (cw, ch), 255, -1)
        cv2.rectangle(roi_mask, (w - cw, 0), (w, ch), 255, -1)
        cv2.rectangle(roi_mask, (0, h - ch), (cw, h), 255, -1)
        cv2.rectangle(roi_mask, (w - cw, h - ch), (w, h), 255, -1)
        raw = cv2.bitwise_and(raw, roi_mask)

    # Clean tiny noise and group letters into cohesive blobs
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k_close, iterations=2)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open, iterations=1)

    # Filter out regions that are either tiny specks or huge background areas
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((cleaned > 127).astype(np.uint8))
    out = np.zeros((h, w), dtype=np.uint8)
    max_area = int(w * h * 0.045)
    min_area = max(40, int(w * h * 0.00015))
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            out[labels == i] = 255

    # Slight dilation to cover anti-aliased halos
    if np.any(out):
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    return out


def auto_detect_video_watermark(
    video_path: Path,
    sample_count: int = 18,
    corners_only: bool = True,
    sensitivity: float = 0.55,
) -> np.ndarray:
    """
    Temporal static watermark detector for videos.
    Samples evenly spaced frames and finds pixels with:
      1) persistent high gradient (sharp logo/text edges present across frames), AND
      2) relatively low temporal variance compared to surrounding motion.
    """
    meta = probe_video(video_path)
    h, w = meta["height"], meta["width"]
    total = max(1, meta["frame_count"])
    count = max(4, min(sample_count, total))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video for watermark detection: {video_path}")

    # Work at reduced resolution for speed, then upscale mask back
    scale = min(1.0, 640.0 / max(w, 1))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))

    grads = []
    grays = []
    try:
        indices = np.linspace(0, max(0, total - 1), count, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            grads.append(cv2.magnitude(gx, gy))
            grays.append(gray)
    finally:
        cap.release()

    if len(grads) < 3:
        return np.zeros((h, w), dtype=np.uint8)

    grad_stack = np.stack(grads, axis=0)
    gray_stack = np.stack(grays, axis=0)

    # Persistent edges: edges present in the 25th percentile of frames
    persistent_grad = np.percentile(grad_stack, 25, axis=0)
    temporal_std = np.std(gray_stack, axis=0)

    sens = float(max(0.1, min(0.95, sensitivity)))
    edge_thr = max(12.0, 42.0 - sens * 26.0)
    std_thr = 18.0 + sens * 22.0

    # A static watermark has strong persistent edges and moderate/low frame-to-frame jitter
    raw = ((persistent_grad > edge_thr) & (temporal_std < std_thr)).astype(np.uint8) * 255

    if corners_only:
        roi_mask = np.zeros((sh, sw), dtype=np.uint8)
        cw = int(sw * 0.30)
        ch = int(sh * 0.18)
        cv2.rectangle(roi_mask, (0, 0), (cw, ch), 255, -1)
        cv2.rectangle(roi_mask, (sw - cw, 0), (sw, ch), 255, -1)
        cv2.rectangle(roi_mask, (0, sh - ch), (cw, sh), 255, -1)
        cv2.rectangle(roi_mask, (sw - cw, sh - ch), (sw, sh), 255, -1)
        raw = cv2.bitwise_and(raw, roi_mask)

    # Group text strokes cleanly
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k_close, iterations=2)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((cleaned > 127).astype(np.uint8))
    out_small = np.zeros((sh, sw), dtype=np.uint8)
    max_area = int(sw * sh * 0.06)
    min_area = max(18, int(sw * sh * 0.0004))
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            out_small[labels == i] = 255

    if not np.any(out_small):
        return np.zeros((h, w), dtype=np.uint8)

    # Dilate and upscale
    out_small = cv2.dilate(out_small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    out = cv2.resize(out_small, (w, h), interpolation=cv2.INTER_NEAREST)
    _, out = cv2.threshold(out, 127, 255, cv2.THRESH_BINARY)
    return out


# ---------------------------------------------------------------------------
# Inpainting Engine
# ---------------------------------------------------------------------------

def _load_lama():
    global _LAMA_MODEL
    if _LAMA_MODEL is None:
        try:
            from simple_lama_inpainting import SimpleLama
        except ImportError as exc:
            raise RuntimeError(
                "AI LaMa mode requires optional dependencies. Install them with:\n"
                "  pip install -r requirements-ai.txt"
            ) from exc
        _LAMA_MODEL = SimpleLama()
    return _LAMA_MODEL


def _match_surrounding_grain(
    original_roi: np.ndarray,
    inpainted_roi: np.ndarray,
    mask_roi: np.ndarray,
    strength: float = 0.35,
) -> np.ndarray:
    """Add subtle realistic film/sensor grain matching the clean outer ring."""
    if strength <= 0:
        return inpainted_roi
    ring_outer = cv2.dilate(mask_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    ring = (ring_outer > 127) & (mask_roi <= 127)
    if np.count_nonzero(ring) < 50:
        return inpainted_roi

    orig_f = original_roi.astype(np.float32)
    smooth = cv2.GaussianBlur(orig_f, (5, 5), 0)
    high_freq = orig_f - smooth
    std_per_ch = np.std(high_freq[ring], axis=0)
    std_per_ch = np.clip(std_per_ch * strength, 0.0, 5.5)
    if float(np.max(std_per_ch)) < 0.35:
        return inpainted_roi

    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, size=inpainted_roi.shape).astype(np.float32) * std_per_ch
    result = np.clip(inpainted_roi.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return result


def _multiscale_inpaint(roi: np.ndarray, mask_roi: np.ndarray, radius: int, flag: int) -> np.ndarray:
    """
    For thick masks, run a half-resolution coarse pass first to preserve smooth
    global gradients and structure before refining at full resolution.
    """
    rh, rw = mask_roi.shape[:2]
    max_dim = max(rh, rw)
    mask_area_ratio = float(np.count_nonzero(mask_roi)) / max(1.0, float(rh * rw))

    if max_dim >= 120 and mask_area_ratio >= 0.08 and min(rh, rw) >= 64:
        sw, sh = max(32, rw // 2), max(32, rh // 2)
        small_img = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask_roi, (sw, sh), interpolation=cv2.INTER_NEAREST)
        coarse = cv2.inpaint(small_img, small_mask, max(3, radius), flag)
        coarse_up = cv2.resize(coarse, (rw, rh), interpolation=cv2.INTER_CUBIC)
        seed = roi.copy()
        inside = mask_roi > 127
        seed[inside] = coarse_up[inside]
        # Thin inner edge refinement
        eroded = cv2.erode(mask_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        border = cv2.subtract(mask_roi, eroded)
        if np.any(border):
            return cv2.inpaint(seed, border, max(3, radius), flag)
        return seed

    return cv2.inpaint(roi, mask_roi, max(3, radius), flag)


def _prepare_mask(mask: np.ndarray, dilate: int) -> np.ndarray:
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    if dilate > 0:
        k = max(1, int(dilate)) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        binary = cv2.dilate(binary, kernel, iterations=1)
    return binary


def inpaint_frame(
    image: np.ndarray,
    mask: np.ndarray,
    method: str = "hybrid",
    dilate: int = 3,
    feather: int = 5,
    radius: int = 5,
    grain_strength: float = 0.3,
) -> np.ndarray:
    """Inpaint masked regions (white=255) on a single BGR image using ROI acceleration."""
    method = method.lower().strip()
    if method == "delogo":
        method = "hybrid"
    if method not in ("hybrid", "telea", "ns", "lama"):
        raise ValueError(f"Unsupported inpaint method '{method}'.")

    h, w = image.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    prep_mask = _prepare_mask(mask, dilate=dilate)
    if not np.any(prep_mask):
        return image.copy()

    result = image.copy()
    # Process each connected component in its own padded ROI for high speed & clean context
    pad = max(24, int(radius) * 4 + int(feather) * 3)
    boxes = mask_to_boxes(prep_mask, min_area=4, pad=pad)
    if not boxes:
        boxes = [(0, 0, w, h)]

    # Merge heavily overlapping ROIs by running on union mask per padded component
    for (x, y, bw, bh) in boxes:
        roi = result[y:y + bh, x:x + bw]
        roi_mask = prep_mask[y:y + bh, x:x + bw]
        if not np.any(roi_mask):
            continue

        if method == "telea":
            repaired = _multiscale_inpaint(roi, roi_mask, radius, cv2.INPAINT_TELEA)
        elif method == "ns":
            repaired = _multiscale_inpaint(roi, roi_mask, radius, cv2.INPAINT_NS)
        elif method == "lama":
            from PIL import Image
            lama = _load_lama()
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            out_pil = lama(Image.fromarray(roi_rgb), Image.fromarray(roi_mask))
            out_np = np.array(out_pil)
            if out_np.shape[:2] != roi.shape[:2]:
                out_np = cv2.resize(out_np, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_CUBIC)
            repaired = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
        else:  # hybrid
            r_telea = _multiscale_inpaint(roi, roi_mask, radius, cv2.INPAINT_TELEA)
            r_ns = _multiscale_inpaint(roi, roi_mask, radius, cv2.INPAINT_NS)
            repaired = cv2.addWeighted(r_telea, 0.62, r_ns, 0.38, 0.0)
            repaired = _match_surrounding_grain(roi, repaired, roi_mask, strength=grain_strength)

        if feather > 0:
            fk = max(1, int(feather)) * 2 + 1
            soft = cv2.GaussianBlur(roi_mask.astype(np.float32) / 255.0, (fk, fk), 0)
            # Keep the core of the mask fully replaced so no ghost watermark leaks through
            core = cv2.erode(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            alpha = np.maximum(soft, (core > 127).astype(np.float32))[..., None]
        else:
            alpha = (roi_mask > 127).astype(np.float32)[..., None]

        blended = repaired.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        result[y:y + bh, x:x + bw] = np.clip(blended, 0, 255).astype(np.uint8)

    return result


# ---------------------------------------------------------------------------
# High-Level Photo & Video Processors
# ---------------------------------------------------------------------------

def resolve_mask_for_image(
    img: np.ndarray,
    boxes: Optional[Sequence[Box]] = None,
    boxes_spec: Optional[str] = None,
    preset: Optional[str] = None,
    mask_path: Optional[Path] = None,
    mask_array: Optional[np.ndarray] = None,
    auto_detect: bool = False,
    auto_corners_only: bool = True,
    sensitivity: float = 0.55,
) -> np.ndarray:
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if mask_array is not None:
        m = mask_array
        if m.ndim == 3:
            m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_or(mask, m)

    if mask_path is not None:
        mask = cv2.bitwise_or(mask, load_mask_file(mask_path, w, h))

    if boxes:
        mask = cv2.bitwise_or(mask, build_mask_from_boxes(h, w, boxes))

    if boxes_spec:
        mask = cv2.bitwise_or(mask, build_mask_from_boxes(h, w, parse_boxes_spec(boxes_spec, w, h)))

    if preset:
        mask = cv2.bitwise_or(mask, build_mask_from_boxes(h, w, [preset_box(preset, w, h)]))

    if auto_detect:
        mask = cv2.bitwise_or(
            mask,
            auto_detect_image_watermark(img, corners_only=auto_corners_only, sensitivity=sensitivity),
        )

    return mask


def process_image(
    input_path: Path,
    output_path: Path,
    *,
    method: str = "hybrid",
    boxes: Optional[Sequence[Box]] = None,
    boxes_spec: Optional[str] = None,
    preset: Optional[str] = None,
    mask_path: Optional[Path] = None,
    mask_array: Optional[np.ndarray] = None,
    auto_detect: bool = False,
    auto_corners_only: bool = True,
    sensitivity: float = 0.55,
    dilate: int = 3,
    feather: int = 5,
    radius: int = 5,
    grain_strength: float = 0.3,
    quality: int = 95,
    progress_cb: Optional[ProgressFn] = None,
) -> dict:
    if progress_cb:
        progress_cb(0, 1, "Reading image...")
    img = read_image_unicode(input_path, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]

    mask = resolve_mask_for_image(
        img,
        boxes=boxes,
        boxes_spec=boxes_spec,
        preset=preset,
        mask_path=mask_path,
        mask_array=mask_array,
        auto_detect=auto_detect,
        auto_corners_only=auto_corners_only,
        sensitivity=sensitivity,
    )

    masked_px = int(np.count_nonzero(mask))
    if masked_px == 0:
        write_image_unicode(output_path, img, quality=quality)
        if progress_cb:
            progress_cb(1, 1, "No watermark region selected/detected; copied original.")
        return {
            "type": "image",
            "input": str(input_path),
            "output": str(output_path),
            "width": w,
            "height": h,
            "method": method,
            "masked_pixels": 0,
            "warning": "No watermark region was specified or detected.",
        }

    if progress_cb:
        progress_cb(0, 1, f"Removing watermark ({method})...")
    cleaned = inpaint_frame(
        img,
        mask,
        method=method,
        dilate=dilate,
        feather=feather,
        radius=radius,
        grain_strength=grain_strength,
    )
    write_image_unicode(output_path, cleaned, quality=quality)
    if progress_cb:
        progress_cb(1, 1, "Image cleaned successfully.")

    return {
        "type": "image",
        "input": str(input_path),
        "output": str(output_path),
        "width": w,
        "height": h,
        "method": method,
        "masked_pixels": masked_px,
    }


def _clamp_delogo_box(box: Box, width: int, height: int) -> Optional[Box]:
    """FFmpeg delogo requires 1px margin from every video border."""
    x, y, bw, bh = box
    x = max(1, min(width - 4, x))
    y = max(1, min(height - 4, y))
    bw = max(2, min(width - x - 1, bw))
    bh = max(2, min(height - y - 1, bh))
    if bw < 2 or bh < 2:
        return None
    return (x, y, bw, bh)


def process_video_delogo(
    input_path: Path,
    output_path: Path,
    boxes: Sequence[Box],
    meta: dict,
    *,
    crf: int = 18,
    preset_enc: str = "medium",
    progress_cb: Optional[ProgressFn] = None,
) -> dict:
    ffmpeg = ensure_ffmpeg()
    w, h = meta["width"], meta["height"]
    safe_boxes = [b for b in (_clamp_delogo_box(bx, w, h) for bx in boxes) if b is not None]
    if not safe_boxes:
        raise ValueError("No valid rectangular box found for FFmpeg delogo filter.")

    filters = [f"delogo=x={x}:y={y}:w={bw}:h={bh}:show=0" for (x, y, bw, bh) in safe_boxes]
    vf = ",".join(filters)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Copy audio when compatible with MP4 container, otherwise transcode to AAC
    out_ext = output_path.suffix.lower()
    acodec = meta.get("audio_codec", "").lower()
    if out_ext == ".mp4" and meta.get("has_audio") and acodec not in {"aac", "mp3", "alac", "ac3", "eac3"}:
        audio_args = ["-c:a", "aac", "-b:a", "192k"]
    else:
        audio_args = ["-c:a", "copy"]

    cmd = [
        ffmpeg, "-y",
        "-i", str(input_path),
        "-vf", vf,
        "-c:v", "libx264",
        "-crf", str(int(crf)),
        "-preset", preset_enc,
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        *audio_args,
        str(output_path),
    ]
    if progress_cb:
        progress_cb(0, max(1, meta["frame_count"]), "Running FFmpeg delogo...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg delogo failed:\n{res.stderr[-1500:]}")
    if progress_cb:
        total = max(1, meta["frame_count"])
        progress_cb(total, total, "Video cleaned with FFmpeg delogo.")

    return {
        "type": "video",
        "input": str(input_path),
        "output": str(output_path),
        "width": w,
        "height": h,
        "fps": meta["fps"],
        "frames": meta["frame_count"],
        "method": "delogo",
        "boxes": safe_boxes,
    }


def process_video(
    input_path: Path,
    output_path: Path,
    *,
    method: str = "hybrid",
    boxes: Optional[Sequence[Box]] = None,
    boxes_spec: Optional[str] = None,
    preset: Optional[str] = None,
    mask_path: Optional[Path] = None,
    mask_array: Optional[np.ndarray] = None,
    auto_detect: bool = False,
    auto_corners_only: bool = True,
    sensitivity: float = 0.55,
    dilate: int = 3,
    feather: int = 5,
    radius: int = 5,
    grain_strength: float = 0.25,
    temporal_smooth: float = 0.30,
    crf: int = 18,
    preset_enc: str = "medium",
    progress_cb: Optional[ProgressFn] = None,
) -> dict:
    meta = probe_video(input_path)
    w, h = meta["width"], meta["height"]
    fps = meta["fps"] if meta["fps"] > 0 else 30.0
    total_frames = max(1, meta["frame_count"])

    # Combine all mask inputs
    mask = np.zeros((h, w), dtype=np.uint8)
    explicit_boxes: List[Box] = []
    if boxes:
        explicit_boxes.extend(clamp_box(b, w, h) for b in boxes if clamp_box(b, w, h) is not None)  # type: ignore[misc]
    if boxes_spec:
        explicit_boxes.extend(parse_boxes_spec(boxes_spec, w, h))
    if preset:
        explicit_boxes.append(preset_box(preset, w, h))
    if explicit_boxes:
        mask = cv2.bitwise_or(mask, build_mask_from_boxes(h, w, explicit_boxes))

    if mask_array is not None:
        m = mask_array
        if m.ndim == 3:
            m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_or(mask, m)

    if mask_path is not None:
        mask = cv2.bitwise_or(mask, load_mask_file(mask_path, w, h))

    if auto_detect:
        if progress_cb:
            progress_cb(0, total_frames, "Auto-detecting static video watermark...")
        detected = auto_detect_video_watermark(
            input_path,
            corners_only=auto_corners_only,
            sensitivity=sensitivity,
        )
        mask = cv2.bitwise_or(mask, detected)

    if not np.any(mask):
        # Nothing masked -> copy original video safely
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(input_path, output_path)
        return {
            "type": "video",
            "input": str(input_path),
            "output": str(output_path),
            "width": w,
            "height": h,
            "fps": fps,
            "frames": meta["frame_count"],
            "method": method,
            "masked_pixels": 0,
            "warning": "No watermark region was specified or detected; copied original.",
        }

    # Ultra-fast FFmpeg delogo path when requested and boxes are available
    if method.lower().strip() == "delogo":
        delogo_boxes = explicit_boxes if explicit_boxes else mask_to_boxes(mask, min_area=12, pad=max(2, dilate))
        return process_video_delogo(
            input_path,
            output_path,
            delogo_boxes,
            meta,
            crf=crf,
            preset_enc=preset_enc,
            progress_cb=progress_cb,
        )

    # Frame-by-frame inpainting streamed directly into FFmpeg with original audio preserved
    ffmpeg = ensure_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure even dimensions for yuv420p compatibility
    out_w = w if w % 2 == 0 else w - 1
    out_h = h if h % 2 == 0 else h - 1

    out_ext = output_path.suffix.lower()
    acodec = meta.get("audio_codec", "").lower()
    if out_ext == ".mp4" and meta.get("has_audio") and acodec not in {"aac", "mp3", "alac", "ac3", "eac3"}:
        audio_args = ["-c:a", "aac", "-b:a", "192k"]
    else:
        audio_args = ["-c:a", "copy"]

    cmd = [
        ffmpeg, "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{fps:.6f}",
        "-i", "-",
        "-i", str(input_path),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264",
        "-crf", str(int(crf)),
        "-preset", preset_enc,
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        *audio_args,
        "-shortest",
        str(output_path),
    ]

    # Precompute dilated mask & ROI boolean for temporal smoothing
    prep_mask = _prepare_mask(mask, dilate=dilate)
    mask_bool = (prep_mask[:out_h, :out_w] > 127)[..., None]

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    stderr_file = tempfile.TemporaryFile()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
    )

    prev_cleaned: Optional[np.ndarray] = None
    processed = 0
    ts = float(max(0.0, min(0.75, temporal_smooth)))

    try:
        assert proc.stdin is not None
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            cleaned = inpaint_frame(
                frame,
                mask,
                method=method,
                dilate=dilate,
                feather=feather,
                radius=radius,
                grain_strength=grain_strength,
            )
            cleaned_out = cleaned[:out_h, :out_w]

            # Subtle temporal stabilization inside masked area to eliminate flicker
            if prev_cleaned is not None and ts > 0:
                diff = np.mean(np.abs(cleaned_out.astype(np.float32) - prev_cleaned.astype(np.float32)))
                if diff < 18.0:
                    blended = (
                        cleaned_out.astype(np.float32) * (1.0 - ts)
                        + prev_cleaned.astype(np.float32) * ts
                    ).astype(np.uint8)
                    cleaned_out = np.where(mask_bool, blended, cleaned_out)

            prev_cleaned = cleaned_out.copy()
            proc.stdin.write(cleaned_out.tobytes())
            processed += 1
            if progress_cb and (processed == 1 or processed % 5 == 0 or processed >= total_frames):
                progress_cb(processed, max(processed, total_frames), f"Processing frame {processed}/{total_frames}")

        proc.stdin.close()
        ret = proc.wait()
        stderr_file.seek(0)
        stderr_bytes = stderr_file.read()
        if ret != 0:
            raise RuntimeError(f"FFmpeg muxing failed (exit {ret}):\n{stderr_bytes.decode('utf-8', 'ignore')[-1500:]}")
    except BrokenPipeError as exc:
        stderr_file.seek(0)
        stderr_bytes = stderr_file.read()
        proc.wait()
        raise RuntimeError(
            f"FFmpeg pipe closed unexpectedly:\n{stderr_bytes.decode('utf-8', 'ignore')[-1500:]}"
        ) from exc
    finally:
        cap.release()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        stderr_file.close()

    if progress_cb:
        progress_cb(processed, max(1, processed), "Video cleaned successfully.")

    return {
        "type": "video",
        "input": str(input_path),
        "output": str(output_path),
        "width": out_w,
        "height": out_h,
        "fps": fps,
        "frames": processed,
        "method": method,
        "masked_pixels": int(np.count_nonzero(mask)),
    }


def process_media(
    input_path: Path,
    output_path: Path,
    **kwargs,
) -> dict:
    if is_image(input_path):
        # Drop video-only kwargs cleanly
        img_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in {"temporal_smooth", "crf", "preset_enc"}
        }
        return process_image(input_path, output_path, **img_kwargs)
    if is_video(input_path):
        vid_kwargs = {k: v for k, v in kwargs.items() if k != "quality"}
        return process_video(input_path, output_path, **vid_kwargs)
    raise ValueError(f"Unsupported media file type: {input_path.name}")


def collect_media_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path] if (is_image(path) or is_video(path)) else []
    files: List[Path] = []
    for p in sorted(path.rglob("*")):
        if not p.is_file():
            continue
        lower_name = p.name.lower()
        if lower_name == "mask.png" or lower_name.endswith("_mask.png"):
            continue
        if is_image(p) or is_video(p):
            files.append(p)
    return files


def default_output_name(input_path: Path) -> str:
    if is_video(input_path):
        return f"{input_path.stem}_clean.mp4"
    return f"{input_path.stem}_clean{input_path.suffix}"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Watermark Remover Studio - Remove watermarks from Photos and Videos",
    )
    p.add_argument("-i", "--input", required=True, help="Input image, video, or directory.")
    p.add_argument("-o", "--output", default="output", help="Output file path or output directory.")
    p.add_argument(
        "-m", "--method",
        default="hybrid",
        choices=SUPPORTED_METHODS,
        help="Removal algorithm (default: hybrid; delogo is ultra-fast for videos).",
    )
    p.add_argument(
        "--box",
        action="append",
        default=[],
        help="Watermark box as x,y,w,h (pixels, 0..1 normalized, or percentages). Repeatable.",
    )
    p.add_argument(
        "--boxes",
        default="",
        help="Multiple semicolon-separated boxes: 'x,y,w,h;x2,y2,w2,h2'.",
    )
    p.add_argument(
        "--preset",
        default="",
        choices=["", *PRESET_NAMES],
        help="Quick corner/position preset (e.g., bottom-right).",
    )
    p.add_argument("--mask", default="", help="Optional mask image path (white=remove, black=keep).")
    p.add_argument(
        "--auto-detect",
        action="store_true",
        help="Automatically detect watermark (edge/brightness for photo; static temporal logo for video).",
    )
    p.add_argument(
        "--full-scan",
        action="store_true",
        help="When using --auto-detect, scan the entire frame instead of only corners.",
    )
    p.add_argument("--sensitivity", type=float, default=0.55, help="Auto-detect sensitivity (0.1 to 0.95).")
    p.add_argument("--dilate", type=int, default=3, help="Expand mask by N pixels to remove halos.")
    p.add_argument("--feather", type=int, default=5, help="Feather blend width in pixels.")
    p.add_argument("--radius", type=int, default=5, help="Inpainting radius in pixels.")
    p.add_argument("--grain", type=float, default=0.30, help="Grain match strength for hybrid mode (0..1).")
    p.add_argument("--temporal-smooth", type=float, default=0.30, help="Video temporal smoothing (0..0.75).")
    p.add_argument("--crf", type=int, default=18, help="Output video H.264 CRF quality (lower=better).")
    p.add_argument("--enc-preset", default="medium", help="FFmpeg x264 preset (ultrafast..slow).")
    p.add_argument("--quality", type=int, default=95, help="Output JPEG/WebP quality (1..100).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.exists():
        print(f"[ERROR] Input path not found: {in_path}", file=sys.stderr)
        return 1

    files = collect_media_files(in_path)
    if not files:
        print(f"[ERROR] No supported photos or videos found in: {in_path}", file=sys.stderr)
        return 1

    combined_boxes_spec = ";".join([b for b in [*args.box, args.boxes] if b and b.strip()])
    mask_path = Path(args.mask) if args.mask else None
    if mask_path and not mask_path.exists():
        print(f"[ERROR] Mask file not found: {mask_path}", file=sys.stderr)
        return 1

    is_batch = in_path.is_dir() or len(files) > 1
    results = []

    for idx, src in enumerate(files, start=1):
        if is_batch:
            dest = out_path / default_output_name(src)
        else:
            if out_path.suffix == "" or out_path.is_dir():
                dest = out_path / default_output_name(src)
            else:
                dest = out_path

        print(f"[{idx}/{len(files)}] Processing {src.name} -> {dest.name} (method={args.method})")

        def _prog(done: int, total: int, msg: str) -> None:
            pct = int(round((done / max(1, total)) * 100))
            if total > 1:
                sys.stdout.write(f"\r  {pct:3d}% | {msg}   ")
                sys.stdout.flush()
                if done >= total:
                    sys.stdout.write("\n")
            else:
                print(f"  {msg}")

        res = process_media(
            src,
            dest,
            method=args.method,
            boxes_spec=combined_boxes_spec or None,
            preset=args.preset or None,
            mask_path=mask_path,
            auto_detect=args.auto_detect,
            auto_corners_only=not args.full_scan,
            sensitivity=args.sensitivity,
            dilate=args.dilate,
            feather=args.feather,
            radius=args.radius,
            grain_strength=args.grain,
            temporal_smooth=args.temporal_smooth,
            crf=args.crf,
            preset_enc=args.enc_preset,
            quality=args.quality,
            progress_cb=_prog,
        )
        results.append(res)
        if res.get("warning"):
            print(f"  [WARN] {res['warning']}")
        else:
            print(f"  [OK] Saved: {dest}")

    print(f"Done. Processed {len(results)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
