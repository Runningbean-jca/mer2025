#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/cropping_tool.py
Given a raw video and a temporal window (start_time, end_time),
crop the corresponding segment into a new mp4 file.
Responsibilities:
- Crop raw video using ffmpeg
- Save cropped clips under CROP_VIDEO_ROOT
"""
from __future__ import annotations
import subprocess
from pathlib import Path
from typing import Tuple
from utils.config import (
    VIDEO_DIR,
    CROP_VIDEO_ROOT,
    CROP_VIDEO_SUFFIX,
)
# ---------------------------------------------------------
# Helper
# ---------------------------------------------------------
def _run_ffmpeg(cmd: list[str]) -> None:
    """
    Run ffmpeg command and raise error if failed.
    """
    try:
        subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"[ffmpeg error]\n"
            f"command: {' '.join(cmd)}\n"
            f"stderr: {e.stderr.decode('utf-8', errors='ignore')}"
        )

# ---------------------------------------------------------
# Core API
# ---------------------------------------------------------
def crop_video_segment(
    video_name: str,                 # e.g. "sample_00000000.mp4"
    time_window: Tuple[float, float], # (start_time, end_time)
    step_id: int,
) -> Path:
    """
    Crop a video segment from raw video using ffmpeg.
    Args:
        video_name: Video filename (must exist in VIDEO_DIR).
        time_window: (start_time, end_time) in seconds.
        step_id: Current reasoning step index, used for naming.
    Returns:
        Path to cropped video clip (mp4).
    """
    start_time, end_time = time_window

    if end_time <= start_time:
        raise ValueError(
            f"Invalid time window: start={start_time}, end={end_time}"
        )

    # Locate raw video
    raw_video_path = VIDEO_DIR / video_name
    if not raw_video_path.exists():
        raise FileNotFoundError(
            f"Raw video not found: {raw_video_path}"
        )

    # Prepare output directory: one folder per original video
    video_stem = Path(video_name).stem
    out_dir = CROP_VIDEO_ROOT / video_stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # Output filename
    out_name = (
        f"step_{step_id:02d}_"
        f"{start_time:.2f}_{end_time:.2f}"
        f"{CROP_VIDEO_SUFFIX}"
    )
    out_path = out_dir / out_name

    # Skip if already exists (idempotent)
    if out_path.exists():
        return out_path

    # ffmpeg command
    # -ss before -i for fast seek
    # -to specifies end time
    # -c copy avoids re-encoding
    cmd = [
        "ffmpeg",
        "-y",                       # overwrite if exists
        "-ss", str(start_time),
        "-to", str(end_time),
        "-i", str(raw_video_path),
        "-c", "copy",
        str(out_path),
    ]

    _run_ffmpeg(cmd)

    return out_path


# ---------------------------------------------------------
# Debug / Standalone Test
# ---------------------------------------------------------
if __name__ == "__main__":
    """
    Simple standalone test.
    """
    test_video = "sample_00000000.mp4"
    test_window = (2.3, 3.7)
    test_step = 1

    clip_path = crop_video_segment(
        video_name=test_video,
        time_window=test_window,
        step_id=test_step,
    )

    print("Cropped video saved to:")
    print(clip_path)
