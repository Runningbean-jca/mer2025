from pathlib import Path

# 1. Project Root
PROJECT_ROOT = Path("/workspace/jca/mer2025/generate_CoTdata2")

# 2. LLM API
BASE_URL = "https://api.nuwaflux.com"
API_KEY = "sk-HvalFyqjWDi1fnTVbhRczmvK8E1oDXEFIiEZALSziFFAVSV9"
MODEL_NAME = "gemini-3-pro-preview"
USE_SYSTEM_INSTRUCTION = True

# 3. Dataset Paths (MER2025)
VIDEO_DIR = Path("/archive/public_data/MER2025_2/train_data")    # Raw video files
ENCODED_VIDEO_DIR = Path("/archive/public_data/MER2025_2/encoded_train_data")     # Pre-encoded Lighthouse features (.pkl)
CANDIDATE_VIDEO_CSV = Path("/workspace/jca/mer2025/data_preparation/G3P_inference_all_final_problematic.csv")     # Candidate videos that REQUIRE CoT (Gemini filtered)
GROUND_TRUTH_CSV = Path("/archive/public_data/MER2025_2/track1_train_disdim.csv")    # Ground truth for verification tool

# 4. Cropping / Intermediate Artifacts
CROP_VIDEO_ROOT = Path("/archive/public_data/MER2025_2/crop_video")
CROP_VIDEO_SUFFIX = ".mp4"

# 5. Output Paths (Final CoT Trajectories)
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
COT_OUTPUT_JSON = OUTPUT_DIR / "G3P_generate_CoTdata.json"    # One JSON file containing all trajectories
COT_OUTPUT_PRETTY = OUTPUT_DIR / "cot.pretty.jsonl"

# 6. Task Constraints
# Emotion label space
LABEL_SET = [
    "neutral",
    "angry",
    "happy",
    "sad",
    "worried",
    "surprise",
]
MAX_STEPS = 8   # Maximum reasoning steps per video
SKIP_ON_MAX_STEP = True    # If MAX_STEPS reached without confident answer → skip video

# 7. Temporal Grounding / Lighthouse Settings
# How many candidate windows to choose from Lighthouse
MAX_TEMPORAL_WINDOWS = 1

# =========================================================
# 9. Sanity Checks (Optional but Recommended)
# =========================================================
def sanity_check():
    """
    Run basic path existence checks.
    Call this once in run_agent.py if needed.
    """
    assert VIDEO_DIR.exists(), f"VIDEO_DIR not found: {VIDEO_DIR}"
    assert ENCODED_VIDEO_DIR.exists(), f"ENCODED_VIDEO_DIR not found: {ENCODED_VIDEO_DIR}"
    assert CANDIDATE_VIDEO_CSV.exists(), f"CANDIDATE_VIDEO_CSV not found: {CANDIDATE_VIDEO_CSV}"
    assert GROUND_TRUTH_CSV.exists(), f"GROUND_TRUTH_CSV not found: {GROUND_TRUTH_CSV}"
    assert CROP_VIDEO_ROOT.exists(), f"CROP_VIDEO_ROOT not found: {CROP_VIDEO_ROOT}"
