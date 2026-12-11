# DAR — Dynamic Ad Replacement

DAR (Dynamic Ad Replacement) is a computer-vision pipeline that detects billboards in video frames and replaces them with a target ad while matching the scene's appearance.

## Highlights

- Trained a YOLO billboard detector on 5,909 images (0.91 mAP50) and used SAM 2.1 masks to warp replacement ads onto billboard boundaries.
- Mapped replacement ads onto detected billboards using OpenCV perspective warping and segmentation masks so the ad follows the billboard outline.
- Adjusted ad brightness to match surrounding frame lighting and fall back to the original frame if detection failed.

## Results (Before / After)

### Clip 2

**Before (original)**

<video src="results/clip2_before.mp4" controls width="720"></video>

[clip2_before.mp4](results/clip2_before.mp4)

**After (DAR output 1)**

<video src="results/clip1_dar_output_1.mp4" controls width="720"></video>

[clip1_dar_output_1.mp4](results/clip1_dar_output_1.mp4)

**After (DAR output 2)**

<video src="results/clip1_dar_output_2.mp4" controls width="720"></video>

[clip1_dar_output_2.mp4](results/clip1_dar_output_2.mp4)

## Process (step-by-step)

1. **Open the input video** (`main.py`) and create an output writer with the same FPS/resolution.
2. **Load models once** (YOLO detector + SAM 2.1) so they are reused for every frame.
3. **Read each frame** and save a temporary frame image for processing.
4. **Detect billboard** with YOLO and pick the best box by confidence/area (`detect.py`).
5. **Segment billboard** with SAM 2.1 to get the billboard mask/polygon.
6. **Match ad lighting** by measuring billboard luminance in LAB space and scaling the ad brightness (`cropper.py`).
7. **Warp the ad** onto the billboard using perspective mapping + mesh/triangle affine warps.
8. **Composite and write** the output frame; if detection/processing fails, write the original frame.
9. **Cleanup** temp files/video handles and save the final output video.

## Repository structure

```text
DAR/
├── main.py        # Video pipeline entry point (frame loop + output video)
├── detect.py      # YOLO billboard detection + SAM segmentation
├── cropper.py     # Lighting match, mesh generation, and ad warping
├── helper.py      # Geometry/utilities (point ordering, mapping, mask checks)
├── lighting.py    # Standalone lighting-matching experiment script
├── train.py       # YOLO training script
├── models/        # Model weights (not tracked in git)
├── test_images/   # Input images/videos/ads (not tracked in git)
├── results/       # Before/after demo videos
└── output/        # Generated outputs (not tracked in git)
```

## Requirements

- Python 3.9+ (recommended)
- OpenCV
- NumPy
- Ultralytics (YOLO + SAM)

Install dependencies:

```bash
pip install opencv-python numpy ultralytics
```

> Note: `ultralytics` may install PyTorch automatically depending on your environment. For GPU training/inference, install the appropriate PyTorch build for your system.

## Setup

1. Clone the repo and install dependencies:

   ```bash
   git clone https://github.com/SKMahesh15/DAR.git
   cd DAR
   pip install opencv-python numpy ultralytics
   ```

2. Add model weights (or update paths in `detect.py`):
   - YOLO billboard detector: `models/train9/weights/best.pt`
   - SAM model: `models/sam2.1_l.pt`

3. Set input/output paths in `main.py` (`video_file`, `ad_file`, `output_file`).

## Usage

### Video

```bash
python main.py
```

- Shows a preview window (`DAR Pipeline`) when `show_preview=True`.
- Press `q` to stop early.
- Saves the composited video to the configured output path.

### Single image

```bash
python cropper.py
```

Runs the same detect → segment → light-match → warp pipeline for one image (paths configured in `cropper.py`).

## Notes

- Some paths are hardcoded for the local machine (`main.py`, `detect.py`, `lighting.py`) — update them for your setup.
- If detection/processing fails on a frame, the pipeline falls back to the original frame to keep the output continuous.
- `lighting.py` is an experimental standalone script; the main pipeline is `main.py` + `cropper.py`.
