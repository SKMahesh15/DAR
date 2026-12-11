# DAR — Dynamic Ad Replacement

DAR (Dynamic Ad Replacement) is a computer-vision pipeline that detects a billboard in an image or video frame, segments its exact shape, adjusts the replacement ad to match the scene lighting, and warps the ad onto the billboard using mesh-based warping.

The project is built around a simple per-frame flow:

1. Detect the billboard with a trained YOLO model.
2. Segment the billboard region with SAM.
3. Match the ad brightness to the billboard lighting.
4. Warp the ad onto the billboard mesh.
5. Write the composited frame to an output video.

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
└── output/        # Generated outputs (not tracked in git)
```

## How it works

### 1. Billboard detection (`detect.py`)

- Loads a custom YOLO model (`best.pt`) for billboard detection.
- Runs prediction on the current frame.
- Picks the best bounding box based on confidence and area.
- Runs SAM (`sam2.1_l.pt`) on that bounding box to produce a segmentation mask/polygon.

### 2. Lighting adjustment (`cropper.py`)

- Builds a billboard mask from the segmented polygon.
- Converts the billboard region to LAB color space.
- Measures the billboard luminance (median L channel).
- Scales the ad's luminance to better match the billboard lighting.
- Applies clipping/limits so the adjustment stays natural.

### 3. Mesh-based warping (`cropper.py`)

- Creates a Delaunay triangulation over the billboard polygon points.
- Keeps triangles whose centroid lies inside the billboard mask.
- Maps each billboard triangle to corresponding coordinates in the ad.
- Perspective-warps the ad to the billboard hull bounding box.
- Applies per-triangle affine warps and copies the result into the frame ROI.

### 4. Video processing (`main.py`)

- Opens the input video and reads its FPS/size.
- Creates an output video writer with matching FPS and resolution.
- Loads detection models once (reused for every frame).
- For each frame:
  - Saves a temporary frame image.
  - Runs detection + segmentation.
  - Warps the ad if a billboard is found.
  - Falls back to the original frame if processing fails.
  - Writes the frame to the output video.
  - Optionally shows a live preview window.
- Cleans up temporary files and releases video resources.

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

## Required model files

This project expects model weights at these paths by default:

- YOLO billboard detector: `/home/skm/Downloads/DAR/models/train9/weights/best.pt`
- SAM model: `/home/skm/Downloads/DAR/models/sam2.1_l.pt`

You can change these defaults in `detect.py` or pass/modify paths in your own script.

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/SKMahesh15/DAR.git
   cd DAR
   ```

2. Install dependencies:

   ```bash
   pip install opencv-python numpy ultralytics
   ```

3. Place model weights in the `models/` directory (or update the paths in `detect.py`).

4. Place your input video/image and replacement ad in a working folder (for example `test_images/`).

## Usage

### Run on a video

Update the paths in `main.py` under the `__main__` block:

```python
base_dir = "/home/skm/Downloads/DAR"
video_file = os.path.join(base_dir, "test_images/clip2.mp4")
ad_file = os.path.join(base_dir, "test_images/McdAd.png")
output_file = os.path.join(base_dir, "output/clip1_dar_output.mp4")
```

Then run:

```bash
python main.py
```

During processing:

- A preview window named `DAR Pipeline` is shown (when `show_preview=True`).
- Press `q` to stop processing early.
- The output video is saved to the configured output path.

### Run on a single image

`cropper.py` includes a simple image-mode entry point. Update the image/ad paths in its `__main__` block and run:

```bash
python cropper.py
```

This runs detection and warps the ad onto the detected billboard for a single image.

## Process / step-by-step pipeline

This is the end-to-end process used by the current code.

### Video pipeline (main flow)

1. **Start the program**
   - Run `python main.py`.
   - `main.py` resolves the input video path, ad path, and output path.

2. **Open input video**
   - `cv2.VideoCapture` opens the source video.
   - The script reads FPS, width, height, and total frame count.

3. **Prepare output video**
   - Creates the output directory if needed.
   - Initializes `cv2.VideoWriter` (`mp4v`) with the same resolution and FPS.

4. **Load models once**
   - Creates a `Detect` instance before the frame loop.
   - This avoids reloading YOLO/SAM for every frame.

5. **Process frames one by one**
   - Read the next frame from the video.
   - Save the frame as a temporary PNG (`temp_frame_processing.png`).
   - Create a `Cropper` for that frame (reusing the loaded detector).

6. **Detect and segment billboard**
   - YOLO predicts billboard bounding boxes.
   - The best box (confidence + area) is selected.
   - SAM segments the billboard inside that box.
   - If no billboard is found, the original frame is kept.

7. **Match ad lighting**
   - Compute billboard luminance statistics in LAB space.
   - Scale the ad luminance toward the billboard median luminance.
   - Clamp the scaling factor to avoid over/under-brightening.

8. **Warp ad onto billboard**
   - Build a triangle mesh over the segmented billboard polygon.
   - Map billboard triangles to ad coordinates.
   - Warp the ad to the billboard region using perspective + affine triangle warps.
   - Composite the warped ad into the original frame.

9. **Write and preview output**
   - Ensure frame size matches the output video size.
   - Write the frame to the output file.
   - Show the frame in a preview window.
   - Press `q` to stop early.

10. **Cleanup and report**
    - Release video capture/writer.
    - Close preview windows.
    - Delete the temporary frame file.
    - Print timing stats and any frames that fell back to the original.

### Single-image pipeline

1. Run `python cropper.py` with configured image/ad paths.
2. `Cropper.process_ad()` loads the image/ad and gets the billboard mask.
3. `Cropper.warp_ad()` adjusts lighting and performs mesh warping.
4. The final composited image is returned (and can be displayed/saved as needed).

## Output behavior and fallback

- If billboard detection/segmentation fails for a frame, the original frame is written to the output video.
- If any processing error occurs on a frame, the pipeline logs the error and continues with the original frame.
- This ensures the output video keeps frame continuity instead of dropping frames.

## Training (optional)

`train.py` contains a basic Ultralytics YOLO training example:

```bash
python train.py
```

Before training, update:

- the base model (`yolo26s.pt` or another YOLO model)
- `data` path (`datasets/data.yaml`)
- training parameters (epochs, image size, batch, device)

## Notes / current limitations

- Some paths are currently hardcoded for the local machine (especially in `main.py`, `detect.py`, and `lighting.py`).
- `lighting.py` is an experimental/standalone script, not the main production pipeline.
- Segmentation quality depends on the YOLO detector and SAM model quality.
- Extreme occlusion, motion blur, or unusual billboard angles may reduce replacement quality.
- The output codec is set to `mp4v` for broad OpenCV compatibility.

## Troubleshooting

- **"Could not open video file"**: Check the input video path.
- **"Could not create output video file"**: Check output directory permissions/path.
- **No billboard found**: The detector did not return a usable box/mask for that frame.
- **Model file not found**: Verify the YOLO/SAM weight paths in `detect.py`.
- **Preview window issues on Linux**: `main.py` sets Qt environment variables (`xcb`) for OpenCV display compatibility.

## License

No license file is currently included in this repository. Add a license if you plan to distribute or open-source the project.
