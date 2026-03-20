#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline video feature extraction using Lighthouse (SlowFast + PANN).
- Loads all .mp4 files from TRAIN_VIDEO_DIR
- Uses CGDETRPredictor.encode_video() to extract and save video+audio features
"""

import os
import sys
import pickle
from tqdm import tqdm

# ============================================================
# 1. Path configuration
# ============================================================

TRAIN_VIDEO_DIR = "/archive/public_data/MER2025_2/train_data"
ENCODED_FEATURE_DIR = "/archive/public_data/MER2025_2/encoded_train_data"

# Make sure output directory exists
os.makedirs(ENCODED_FEATURE_DIR, exist_ok=True)

# ============================================================
# 2. Import Lighthouse
# ============================================================

# IMPORTANT: Use Lighthouse as an external dependency
sys.path.append("/workspace/jca/lighthouse")

from lighthouse.models import CGDETRPredictor


# ============================================================
# 3. Lighthouse model configuration
# ============================================================
# Change to "cuda" if GPU is available and desired
DEVICE = "cpu"

# Lighthouse weights and backbone paths
LIGHTHOUSE_WEIGHT_DIR = "/workspace/jca/lighthouse/gradio_demo/weights"
LIGHTHOUSE_CKPT = os.path.join(
    LIGHTHOUSE_WEIGHT_DIR, "clip_slowfast_cg_detr_qvhighlight.ckpt"
)

SLOWFAST_CKPT = "/workspace/jca/lighthouse/SLOWFAST_8x8_R50.pkl"
PANN_CKPT = "/workspace/jca/lighthouse/Cnn14_mAP=0.431.pth"  # enable audio branch


# ============================================================
# 4. Video feature cache class
# ============================================================
class VideoFeatureCache:
    def __init__(self):
        print("[INFO] Initializing CGDETRPredictor ...")
        self.model = CGDETRPredictor(
            weight_path=LIGHTHOUSE_CKPT,
            device=DEVICE,
            feature_name="clip_slowfast",
            slowfast_path=SLOWFAST_CKPT,
            pann_path=PANN_CKPT,   # <-- audio branch ENABLED
        )

    def encode_and_save(self, video_path: str):
        """
        Encode a single video and save its features.
        """
        video_name = os.path.basename(video_path)
        feature_name = video_name.replace(".mp4", ".pkl")
        feature_path = os.path.join(ENCODED_FEATURE_DIR, feature_name)

        # Skip if already encoded
        if os.path.exists(feature_path):
            return

        try:
            # Encode video (SlowFast + PANN handled internally)
            features = self.model.encode_video(video_path)

            # Save features
            with open(feature_path, "wb") as f:
                pickle.dump(features, f)

        except Exception as e:
            print(f"[ERROR] Failed to encode {video_name}: {e}")

    def build_cache(self):
        """
        Encode all mp4 videos in TRAIN_VIDEO_DIR.
        """
        video_files = sorted(
            f for f in os.listdir(TRAIN_VIDEO_DIR) if f.endswith(".mp4")
        )

        print(f"[INFO] Found {len(video_files)} videos to encode.")
        print(f"[INFO] Output directory: {ENCODED_FEATURE_DIR}")
        print(f"[INFO] Device: {DEVICE}")
        print("[INFO] Audio branch (PANN): ENABLED")

        for video_file in tqdm(video_files, desc="Encoding videos"):
            video_path = os.path.join(TRAIN_VIDEO_DIR, video_file)
            self.encode_and_save(video_path)


# ============================================================
# 5. Main
# ============================================================

if __name__ == "__main__":
    cache = VideoFeatureCache()
    cache.build_cache()

    print("[INFO] Video feature extraction completed.")
