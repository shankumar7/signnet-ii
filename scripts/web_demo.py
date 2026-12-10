"""Optional browser demo for SignNet II's sign-to-text model.

Run from the repository root with ``python scripts/web_demo.py``. By default,
Gradio binds only to localhost and does not create a public share link.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import gradio as gr  # noqa: E402

from signnet.body import BodyTracker  # noqa: E402
from signnet.translator import SignToText  # noqa: E402

MAX_FRAMES = 900
SAMPLE_VIDEO = ROOT / "data" / "sample_video.mp4"


def recognize_video(video_path: str | None) -> tuple[str, str]:
    """Recognize a short uploaded clip and return its sentence and summary."""
    if not video_path:
        return "", "Choose a video clip to begin."

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return "", "Could not read this video. Try an MP4, MOV, or AVI clip."

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count > MAX_FRAMES:
        capture.release()
        return "", f"Clip is too long ({frame_count} frames). Please use a clip of at most {MAX_FRAMES} frames."

    translator = SignToText()
    processed = 0
    detected = 0
    truncated = False
    try:
        with BodyTracker(static_images=False) as tracker:
            while True:
                # Some containers report zero or inaccurate frame counts, so
                # enforce the limit while decoding as well as from metadata.
                if processed >= MAX_FRAMES:
                    truncated = True
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                hit = tracker.detect(frame)
                translator.update(hit[0] if hit else None)
                processed += 1
                detected += int(hit is not None)
    finally:
        capture.release()

    if processed == 0:
        return "", "No readable frames were found in this video."
    if detected == 0:
        return "", f"Processed {processed} frames, but no hands were detected. Try brighter lighting and keep both hands in frame."

    sentence = translator.sentence or "No sign stayed stable long enough to add to the sentence."
    duration = processed / fps if fps and fps > 0 else None
    duration_text = f" ({duration:.1f} seconds)" if duration else ""
    details = f"Processed {processed} frames{duration_text}; detected hands in {detected} frames. "
    if truncated:
        details += f"Stopped at the {MAX_FRAMES}-frame limit. "
    details += "This demo recognizes 18 isolated signs and is not continuous sign-language translation."
    return sentence, details


with gr.Blocks(title="SignNet II browser demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """# SignNet II · Browser demo
Try the sign-to-text model with a short video. The included sample clip is available in `data/sample_video.mp4`.

**Scope:** this model classifies 18 everyday ASL signs frame by frame. It does not interpret ASL grammar or continuous signing. Predictions depend on lighting, framing, and the signer. The uploaded clip is processed by this local Python app; do not upload private or sensitive video."""
    )
    with gr.Row():
        video = gr.Video(label="Short sign clip", sources=["upload"], format="mp4")
        output = gr.Textbox(label="Recognized signs", lines=4, interactive=False)
    details = gr.Markdown()
    run = gr.Button("Recognize signs", variant="primary")
    run.click(recognize_video, inputs=video, outputs=[output, details])
    gr.Examples(examples=[[str(SAMPLE_VIDEO)]], inputs=video, label="Try the included sample")


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
