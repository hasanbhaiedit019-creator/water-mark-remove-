# Watermark Remover Studio (Photo & Video)

A complete, GitHub-ready **Photo & Video Watermark Remover** that runs directly inside **GitHub Actions**, **GitHub Codespaces**, **GitHub Pages** (photo-only instant mode), or **locally on your PC**.

> **Bangla / Banglish Quick Summary:** Ei repo ta GitHub e push kore dile **konokichu PC te install charai** GitHub Actions diye photo ar video both-er watermark remove korte parben, othoba **Codespaces** open kore browser e brush/box draw kore clean korte parben!

---

## What It Supports

- **Photos:** PNG, JPG, JPEG, WEBP, BMP, TIFF
- **Videos:** MP4, MOV, MKV, AVI, WEBM, M4V (keeps original FPS, resolution & **audio track**)
- **5 Removal Modes:**
  - `hybrid` *(default)* — Multi-scale Telea + Navier-Stokes + grain matching + feathered edges
  - `delogo` *(video only)* — Ultra-fast FFmpeg `delogo` filter for rectangular logos/watermarks
  - `telea` — OpenCV Fast Marching inpainting
  - `ns` — OpenCV Navier-Stokes edge continuation
  - `lama` *(optional AI)* — Deep-learning LaMa inpainting (`requirements-ai.txt`)
- **Smart Targeting:**
  - Interactive **Brush / Box / Eraser** Web UI with **Video Timeline Scrubber**
  - **Auto-Detect** (brightness/edge contrast for photos; temporal static logo detection for videos)
  - Quick corner presets (`bottom-right`, `bottom-left`, `top-right`, `top-left`, `bottom-center`, `top-center`)
  - Multiple custom boxes (`x,y,w,h` in pixels, `0..1` normalized, or `%`)
  - Custom `mask.png` (white = remove, black = keep)

---

## 3 Ways to Run on GitHub

### 1. GitHub Actions (No Install — Run Directly on GitHub!)
1. Push this repository to your GitHub account.
2. Upload your photo(s)/video(s) into the `input/` folder (or copy a direct download URL).
   - Optional: upload `input/mask.png` if you want an exact custom mask.
3. Go to **Actions → Remove Watermark (Photo & Video) → Run workflow**.
4. Pick:
   - `method`: `hybrid` (best quality) or `delogo` (fastest for video) or `lama` (AI)
   - `preset`: e.g. `bottom-right` (or leave `none` if using `boxes` / `auto_detect`)
   - `boxes`: optional e.g. `75%,85%,22%,12%` (separate multiple with `;`)
   - `auto_detect`: `true` or `false`
5. Wait for the workflow to finish → download **`cleaned-media`** from **Artifacts**!

### 2. GitHub Codespaces (Interactive Web UI with Brush & Box)
1. Click **Code → Codespaces → Create codespace on main**.
2. Once the terminal is ready, run:
   ```bash
   python app.py --host 0.0.0.0 --port 8000
   ```
3. Open the forwarded port **`8000`** link in your browser.
4. Drag & drop any photo or video, paint over the watermark (or click **Auto-Detect**), adjust settings, click **Remove Watermark**, preview Before/After, and download!

### 3. GitHub Pages (Instant Browser-Only Photo & Video Mode)
1. Go to **Settings → Pages → Build and deployment**.
2. Set **Source** to **Deploy from a branch** → branch `main` → folder `/docs`.
3. Open your live site `https://<username>.github.io/<repo>/` for instant client-side **photo & video** cleanup (files never leave your browser; video keeps audio via MediaRecorder).

---

## Local Usage (Windows / macOS / Linux)

### Install
```bash
pip install -r requirements.txt
# FFmpeg is required for videos:
# Ubuntu: sudo apt install ffmpeg | macOS: brew install ffmpeg | Windows: winget install Gyan.FFmpeg

# Optional AI LaMa model:
pip install -r requirements-ai.txt
```

### Run Interactive Web UI
```bash
python app.py --port 8000
```
Then open `http://127.0.0.1:8000`.

### Run via CLI
```bash
# Auto-detect corner watermark on a photo
python watermark_remover.py -i photo.jpg -o output/ --auto-detect

# Remove bottom-right watermark on a video super fast using FFmpeg delogo
python watermark_remover.py -i video.mp4 -o output/ -m delogo --preset bottom-right

# Remove custom box (percentage or pixels) with hybrid inpainting
python watermark_remover.py -i video.mp4 -o output/ -m hybrid --boxes "72%,84%,25%,12%"

# Remove multiple watermarks at once
python watermark_remover.py -i photo.png -o output/ --boxes "20,20,140,45;820,650,180,55"

# Batch process everything inside input/
python watermark_remover.py -i input/ -o output/ --auto-detect
```

---

## Push This Repo to GitHub

```bash
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
git branch -M main
git push -u origin main
```

---

## Repository Structure

```text
watermark-remover-studio/
├── .devcontainer/devcontainer.json         # GitHub Codespaces setup
├── .github/workflows/remove-watermark.yml  # GitHub Actions cloud runner
├── docs/index.html                         # GitHub Pages photo-only tool
├── static/index.html                       # Full Photo & Video Web Studio UI
├── input/                                  # Drop files here for GitHub Actions
├── output/                                 # Cleaned exports (ignored by git)
├── tests/smoke_test.py                     # End-to-end automated verification
├── app.py                                  # Zero-framework Python Web Server
├── watermark_remover.py                    # Core Photo & Video Engine + CLI
├── requirements.txt                        # Core deps (OpenCV, NumPy, Pillow)
├── requirements-ai.txt                     # Optional AI LaMa deps
└── README.md
```

---

## Responsible Use
Only remove watermarks from media you own or have explicit permission to edit.

## License
MIT License — see [LICENSE](LICENSE).
