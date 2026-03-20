import json
import time
import os
from pathlib import Path
from tqdm import tqdm

import torch
from transformers import AutoModel, AutoTokenizer

# ============================
# 1. 配置区（保持不变）
# ============================

MODEL_PATH = "/models/InteractiveOmni-8B"

VIDEO_DIR = Path("/models/MER2025_2/train_data")
OUTPUT_JSON = Path("/workspace/jca/mer2025/data_preparation/InteractiveOmni_inference_all_confidence_result.json")

MAX_VIDEOS = 7369
SLEEP_BETWEEN_REQUESTS = 0.2   # 本地模型不需要太久 sleep

# ============================
# 2. Prompt（完全不变）
# ============================

BASE_PROMPT = (
    "You are given a video and a fixed emotion label set:\n"
    "['neutral', 'angry', 'happy', 'sad', 'worried', 'surprise'].\n\n"
    "Your task is NOT to always classify the emotion.\n\n"
    "Instead, decide whether:\n"
    "After watching the video ONCE from start to end,\n"
    "you already have enough evidence and high confidence\n"
    "to determine which ONE emotion from the list best represents\n"
    "the emotion conveyed by the video.\n\n"
    "If you can confidently determine the emotion WITHOUT rewatching,\n"
    "respond ONLY in this JSON format:\n\n"
    "{\n"
    '  "provide_answer_once": "Yes",\n'
    '  "predicted_label": "<ONE label from the list>",\n'
    '  "evidence": "<brief explanation>"\n'
    "}\n\n"
    "If you NEED to rewatch parts of the video to be confident,\n"
    "respond ONLY with:\n\n"
    '{ "provide_answer_once": "No" }\n\n'
    "Do not include any extra text."
)

# ============================
# 3. 加载模型
# ============================

print("🔧 Loading InteractiveOmni-8B ...")

model = AutoModel.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
).eval().cuda()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    use_fast=True
)

# 推理参数
max_num = 12
frame = 8
generation_config = dict(
    max_new_tokens=512,
    do_sample=False,
    temperature=0.1,
)

# ============================
# 4. 加载已有结果（支持断点续跑）
# ============================

results = []
processed_paths = set()

if OUTPUT_JSON.exists():
    with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
        try:
            results = json.load(f)
            processed_paths = {
                r["video_path"]
                for r in results
                if r.get("llm_answer") is not None
            }
            print(f"⏭️ Skipping {len(processed_paths)} already processed videos.")
        except Exception:
            results = []

# ============================
# 5. 主推理循环
# ============================

all_videos = sorted(VIDEO_DIR.glob("*.mp4"))[:MAX_VIDEOS]

print(f"\n🚀 Start InteractiveOmni inference on {len(all_videos)} videos")

for video_path in tqdm(all_videos, desc="InteractiveOmni-8B"):
    if str(video_path) in processed_paths:
        continue

    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": str(video_path),
                    },
                    {
                        "type": "text",
                        "text": BASE_PROMPT,
                    },
                ],
            }
        ]

        response = model.chat(
            tokenizer,
            generation_config,
            messages,
            max_num,
            frame,
        )

        final_text = response.strip() if isinstance(response, str) else str(response)

        results.append({
            "video_path": str(video_path),
            "video_name": video_path.name,
            "llm_answer": final_text,
            "usage": None,   # 本地模型不提供 token 统计
        })

    except Exception as e:
        print(f"\n❌ Error on {video_path.name}: {e}")
        results.append({
            "video_path": str(video_path),
            "video_name": video_path.name,
            "llm_answer": None,
            "error": str(e),
        })

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    time.sleep(SLEEP_BETWEEN_REQUESTS)

print("\n✅ All tasks finished!")
print(f"📁 Results saved to: {OUTPUT_JSON}")
