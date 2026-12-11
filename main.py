import os
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"
os.environ["QT_LOGGING_RULES"] = "*.warning=false"

import cv2
import time
from detect import Detect
from cropper import Cropper

def process_video(video_path, ad_path, output_path, show_preview=True):
    # 1. Open the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    # Read the source video properties so the output video matches it
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # some files report 0 fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output video writer (same fps and size as the source)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        print("Error: Could not create output video file.")
        cap.release()
        return

    # Temporary frame file lives next to the input video (so it does not depend on where you run the script from).
    # PNG instead of JPG so the frame is not re-compressed (lossy) on every single frame.
    temp_frame_path = os.path.join(os.path.dirname(os.path.abspath(video_path)), "temp_frame_processing.png")

    # 2. Load the detection models ONCE before the loop
    print("Loading detection models...")
    detector = Detect(temp_frame_path)  # path is just for init, we'll update per frame
    print("Models loaded. Starting video processing. Press 'q' in the preview window to quit.")

    frame_count = 0
    failed_frames = []
    stopped_by_user = False
    start_time = time.time()

    if show_preview:
        cv2.namedWindow("DAR Pipeline", cv2.WINDOW_NORMAL)

    # try/finally so the output video is always closed properly, even on Ctrl+C
    try:
        # 3. The Frame Loop
        while cap.isOpened():
            ret, frame = cap.read()
            
            # If the video ends or frame drops, break the loop
            if not ret or frame is None:
                print("Video ended.")
                break

            frame_count += 1

            # Default output is the untouched original frame, so a frame can never be missing from the video
            out_frame = frame
            t0 = t1 = t2 = time.time()

            try:
                # 4. Save the current frame to disk temporarily
                if not cv2.imwrite(temp_frame_path, frame):
                    raise IOError(f"could not write {temp_frame_path}")

                # 5. Initialize the Cropper for this specific frame, reusing the detector
                crop = Cropper(temp_frame_path, ad_path, detector=detector)
                
                # 6. Run the detection logic
                t0 = time.time()
                w_ad, h_ad, h_base, w_base, mask_binary, if_found = crop.process_ad()
                t1 = time.time()

                # 7. If the billboard is found, warp it. Otherwise, keep the original frame.
                if if_found:
                    final_frame, warped_ad = crop.warp_ad()
                    out_frame = final_frame
                t2 = time.time()

            except Exception as e:
                # Any failure on this frame (no mask, bad mesh, ...) -> write the original frame and carry on
                out_frame = frame
                t0 = t1 = t2 = time.time()
                failed_frames.append(frame_count)
                print(f"Frame {frame_count}: processing failed ({type(e).__name__}: {e}) -> using the original frame")

            # The writer silently drops frames that are not exactly the video size
            if out_frame.shape[1] != width or out_frame.shape[0] != height:
                out_frame = cv2.resize(out_frame, (width, height))

            # 8. Write the frame into the output video and show a live preview
            out.write(out_frame)

            print(f"Frame {frame_count}/{total_frames} over | detect+segment: {t1 - t0:.2f}s | lighting+warp: {t2 - t1:.2f}s")

            if show_preview:
                cv2.imshow("DAR Pipeline", out_frame)

                # 9. waitKey(1) = wait 1 ms and move on (waitKey(0) would wait for a key press forever)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stopped_by_user = True
                    print("Stopped by user.")
                    break

    finally:
        # 10. Clean up: close the video files, windows and delete the temporary frame file
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        if os.path.exists(temp_frame_path):
            os.remove(temp_frame_path)

    if frame_count > 0:
        elapsed = time.time() - start_time
        print(f"Done. {frame_count} frames in {elapsed:.1f}s ({elapsed / frame_count:.2f} s/frame)")
        if failed_frames:
            print(f"{len(failed_frames)} frame(s) fell back to the original: {failed_frames}")
        if not stopped_by_user and frame_count < total_frames:
            print(f"Note: read {frame_count} of {total_frames} frames (the reported frame count can be inaccurate)")
        print(f"Saved output video to: {output_path}")


if __name__ == "__main__":
    base_dir = "/home/skm/Downloads/DAR"
    video_file = os.path.join(base_dir, "test_images/clip2.mp4")
    ad_file = os.path.join(base_dir, "test_images/McdAd.png")
    output_file = os.path.join(base_dir, "output/clip1_dar_output.mp4")
    
    process_video(video_file, ad_file, output_file, show_preview=True)