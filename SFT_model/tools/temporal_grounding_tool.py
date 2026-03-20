"""
tools/temporal_grounding_tool.py
Temporal grounding tool based on Lighthouse (CG-DETR).
Given a natural language query and a pre-encoded video feature (.pkl),
it returns the most relevant temporal window(s) with confidence.

This tool:
- DOES NOT re-encode videos
- ONLY consumes precomputed .pkl features
- Returns top-K windows sorted by confidence
"""
from __future__ import annotations
import os
import pickle
from pathlib import Path
from typing import List, Tuple
import torch
from lighthouse.models import CGDETRPredictor
from utils.config import (
    ENCODED_VIDEO_DIR,
    MAX_TEMPORAL_WINDOWS,
)

# ---------------------------------------------------------
# Helper: Lighthouse model singleton
# ---------------------------------------------------------
_LH_MODEL: CGDETRPredictor | None = None
def _get_lighthouse_model() -> CGDETRPredictor:
    """
    Lazily initialize Lighthouse CGDETRPredictor.
    This avoids re-loading the model for every call.
    """
    global _LH_MODEL
    if _LH_MODEL is not None:
        return _LH_MODEL

    # device = "cuda" if torch.cuda.is_available() else "cpu"
    device = "cpu"
    weight_dir = "/workspace/jca/lighthouse/gradio_demo/weights"
    ckpt_path = os.path.join(
        weight_dir,
        "clip_slowfast_cg_detr_qvhighlight.ckpt",
    )

    slowfast_path = "/workspace/jca/lighthouse/SLOWFAST_8x8_R50.pkl"
    PANN_CKPT = "/workspace/jca/lighthouse/Cnn14_mAP=0.431.pth"

    _LH_MODEL = CGDETRPredictor(
        ckpt_path,
        device=device,
        feature_name="clip_slowfast",
        slowfast_path=slowfast_path,
        pann_path=PANN_CKPT,  # audio features are included (used implicitly by CG-DETR)
    )

    return _LH_MODEL


# ---------------------------------------------------------
# Core API
# ---------------------------------------------------------
def temporal_grounding(
    query: str,
    video_name: str,    # video_name = "sample_00000000.mp4"
) -> List[Tuple[float, float, float]]:
    """
    Run temporal grounding on a pre-encoded video.
    Args:
        query:
            Natural language query describing the evidence to search for.
            Example: "the moment when the man raises his voice"
        video_name:
            Video filename, e.g. "sample_00000123.mp4"
    Returns:
        List of (start_time, end_time, confidence),
        sorted by confidence (descending),
        length <= MAX_TEMPORAL_WINDOWS.
    """
    # Locate encoded feature file
    feature_path = ENCODED_VIDEO_DIR / f"{Path(video_name).stem}.pkl"
    if not feature_path.exists():
        raise FileNotFoundError(
            f"Encoded feature not found for video: {video_name} "
            f"(expected at {feature_path})"
        )

    # Load encoded feature
    # Lighthouse expects the "video" object returned by encode_video,
    # but internally this is just the loaded feature dict.
    with open(feature_path, "rb") as f:
        video_feature = pickle.load(f)

    # Predict temporal windows
    model = _get_lighthouse_model()

    with torch.no_grad():
        prediction = model.predict(query, video_feature)

    if prediction is None or "pred_relevant_windows" not in prediction:
        return []

    windows = prediction["pred_relevant_windows"]

    # Each window: [t_start, t_end, confidence]
    # Ensure float conversion and sorting
    parsed: List[Tuple[float, float, float]] = []
    for w in windows:
        if len(w) != 3:
            continue
        t1, t2, conf = float(w[0]), float(w[1]), float(w[2])
        parsed.append((t1, t2, conf))

    parsed.sort(key=lambda x: x[2], reverse=True)

    return parsed[:MAX_TEMPORAL_WINDOWS]

# ---------------------------------------------------------
# Debug
# ---------------------------------------------------------
if __name__ == "__main__":
    """
    Simple standalone test.
    """
    test_query = "the moment when the man raises his voice"
    test_video = "sample_00000000.mp4"

    results = temporal_grounding(test_query, test_video)
    print("Temporal grounding results:")
    for r in results:
        print(r)
