#!/usr/bin/env python3
"""
End-to-end smoke tests for Watermark Remover Studio.
Creates temporary synthetic photo + video (with audio) containing a watermark,
tests CLI modes (hybrid, delogo, auto-detect, batch), and tests the Web Studio API.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
import watermark_remover as wr  # noqa: E402


def _make_sample_photo(path: Path) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    w, h = 640, 360
    # Smooth diagonal gradient background
    xs = np.linspace(40, 120, w, dtype=np.float32)
    ys = np.linspace(60, 160, h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    bg = np.stack([
        grid_y,
        (grid_x + grid_y) * 0.45,
        grid_x * 0.85,
    ], axis=-1).astype(np.uint8)

    watermarked = bg.copy()
    box = (445, 295, 175, 45)
    cv2.putText(watermarked, "DEMO WM", (455, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    wr.write_image_unicode(path, watermarked)
    return bg, box


def _make_sample_video_with_audio(path: Path) -> tuple[int, int, int, int]:
    w, h, fps, frames = 480, 270, 15, 24
    raw_vid = path.with_suffix(".silent.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_vid), fourcc, fps, (w, h))
    box = (310, 218, 156, 38)
    for i in range(frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (65, 85, 110)
        # Moving ball so background has real motion
        cx = int(60 + (i / max(1, frames - 1)) * 240)
        cy = int(110 + 35 * np.sin(i * 0.35))
        cv2.circle(frame, (cx, cy), 28, (50, 190, 240), -1)
        # Persistent static watermark in bottom-right
        cv2.putText(frame, "SAMPLE WM", (318, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
    writer.release()

    # Mux a 440Hz sine audio track with FFmpeg
    dur = frames / fps
    cmd = [
        wr.ensure_ffmpeg(), "-y",
        "-i", str(raw_vid),
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur:.2f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        "-c:a", "aac", "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    raw_vid.unlink(missing_ok=True)
    return box


def _mean_diff_in_box(img_a: np.ndarray, img_b: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x, y, w, h = box
    return float(np.mean(np.abs(img_a[y:y+h, x:x+w].astype(np.float32) - img_b[y:y+h, x:x+w].astype(np.float32))))


def run_tests() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        photo = td / "sample.png"
        video = td / "sample.mp4"
        out_dir = td / "out"
        out_dir.mkdir()

        print("1. Generating synthetic photo & video with audio...")
        clean_ref, photo_box = _make_sample_photo(photo)
        wm_img = wr.read_image_unicode(photo)
        vid_box = _make_sample_video_with_audio(video)

        # Photo test: hybrid + explicit box
        p_out_box = out_dir / "photo_box.png"
        res1 = wr.process_image(photo, p_out_box, method="hybrid", boxes=[photo_box])
        repaired_box = wr.read_image_unicode(p_out_box)
        diff_before = _mean_diff_in_box(wm_img, clean_ref, photo_box)
        diff_after = _mean_diff_in_box(repaired_box, clean_ref, photo_box)
        print(f"   [Photo hybrid box] err before={diff_before:.2f}, after={diff_after:.2f}")
        assert diff_after < diff_before * 0.25, "Photo box inpainting did not reduce watermark error enough"
        assert res1["masked_pixels"] > 0

        # Photo test: auto-detect
        p_out_auto = out_dir / "photo_auto.png"
        res2 = wr.process_image(photo, p_out_auto, method="hybrid", auto_detect=True)
        repaired_auto = wr.read_image_unicode(p_out_auto)
        diff_auto = _mean_diff_in_box(repaired_auto, clean_ref, photo_box)
        print(f"   [Photo auto-detect] masked_px={res2['masked_pixels']}, err after={diff_auto:.2f}")
        assert res2["masked_pixels"] > 200, "Photo auto-detect missed watermark"
        assert diff_auto < diff_before * 0.35, "Photo auto-detect cleanup did not sufficiently remove watermark"

        # Video test: FFmpeg delogo + audio preservation
        v_out_delogo = out_dir / "video_delogo.mp4"
        res3 = wr.process_video(video, v_out_delogo, method="delogo", boxes=[vid_box])
        meta_delogo = wr.probe_video(v_out_delogo)
        print(f"   [Video delogo] {meta_delogo['width']}x{meta_delogo['height']} audio={meta_delogo['has_audio']}")
        assert meta_delogo["width"] == 480 and meta_delogo["height"] == 270
        assert meta_delogo["has_audio"], "Audio track was lost in delogo output!"
        assert res3["method"] == "delogo"

        # Video test: Hybrid temporal-smoothed inpainting + auto-detect + audio preservation
        v_out_hybrid = out_dir / "video_hybrid.mp4"
        res4 = wr.process_video(video, v_out_hybrid, method="hybrid", auto_detect=True, temporal_smooth=0.35)
        meta_hybrid = wr.probe_video(v_out_hybrid)
        print(f"   [Video hybrid auto] masked_px={res4.get('masked_pixels')} frames={meta_hybrid['frames' if 'frames' in meta_hybrid else 'frame_count']} audio={meta_hybrid['has_audio']}")
        assert meta_hybrid["has_audio"], "Audio track was lost in hybrid video output!"
        assert res4["masked_pixels"] > 100, "Video temporal auto-detect missed static watermark!"

        # Check batch ignores mask.png
        batch_dir = td / "batch"
        batch_dir.mkdir()
        (batch_dir / "mask.png").write_bytes(photo.read_bytes())
        (batch_dir / "real.png").write_bytes(photo.read_bytes())
        found = wr.collect_media_files(batch_dir)
        assert [p.name for p in found] == ["real.png"], f"Expected only real.png, got {found}"
        print("   [Batch filter] mask.png properly ignored.")

        # Web Studio API end-to-end test
        print("2. Testing Web Studio HTTP API...")
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.StudioHandler)
        port = server.server_address[1]
        thr = threading.Thread(target=server.serve_forever, daemon=True)
        thr.start()
        base = f"http://127.0.0.1:{port}"
        try:
            health = json.loads(urllib.request.urlopen(f"{base}/api/health").read())
            assert health["ok"] and health["ffmpeg"], f"Unexpected health: {health}"

            # Upload video
            req = urllib.request.Request(
                f"{base}/api/upload?filename=test_clip.mp4",
                data=video.read_bytes(),
                method="POST",
            )
            up = json.loads(urllib.request.urlopen(req).read())
            fid = up["file_id"]
            assert up["type"] == "video" and up["has_audio"]

            # Fetch preview frame
            frame_bytes = urllib.request.urlopen(f"{base}/api/frame?file_id={fid}&t=0.5").read()
            assert frame_bytes[:2] == b"\xff\xd8", "Preview frame is not JPEG"

            # Autodetect via API
            ad_req = urllib.request.Request(
                f"{base}/api/autodetect",
                data=json.dumps({"file_id": fid, "sensitivity": 0.55}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            ad = json.loads(urllib.request.urlopen(ad_req).read())
            assert ad["ok"] and ad["masked_pixels"] > 100

            # Process via API using returned mask
            pr_req = urllib.request.Request(
                f"{base}/api/process",
                data=json.dumps({
                    "file_id": fid,
                    "method": "delogo",
                    "mask_data_url": ad["mask_data_url"],
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            job_id = json.loads(urllib.request.urlopen(pr_req).read())["job_id"]

            # Poll until complete
            for _ in range(60):
                job = json.loads(urllib.request.urlopen(f"{base}/api/job/{job_id}").read())
                if job["status"] in ("done", "error"):
                    break
                time.sleep(0.25)
            assert job["status"] == "done", f"Web job failed: {job}"

            # Download result bytes
            result_bytes = urllib.request.urlopen(f"{base}{job['output_url']}").read()
            assert len(result_bytes) > 5000, "Output video too small"
            print(f"   [Web API] Upload + Frame + AutoDetect + Delogo + Download OK ({len(result_bytes)} bytes)")
        finally:
            server.shutdown()
            server.server_close()

        # Check config files parse cleanly
        json.loads((ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8"))
        print("3. devcontainer.json parsed OK.")

        # Clean up temporary runtime files created by app.py test
        import shutil
        shutil.rmtree(ROOT / "tmp_studio", ignore_errors=True)

    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_tests()
