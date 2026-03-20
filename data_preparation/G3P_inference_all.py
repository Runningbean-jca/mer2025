import json
import time
import os
import random
from pathlib import Path
from tqdm import tqdm

from google import genai
from google.genai import types


# ============================
# 1. 配置区
# ============================
API_KEY = "sk-4zdw8fOocUb3Wn8SxjePRnpeQBxIrTqHK2beM3ciISk52Izj"
BASE_URL = "https://api.nuwaapi.com"
MODEL_NAME = "gemini-3-pro-preview"

VIDEO_DIR = Path("/archive/public_data/MER2025_2/train_data")
OUTPUT_JSON = Path("/workspace/jca/mer2025/data_preparation/G3P_inference_all_03.json")

MAX_VIDEOS = 7369
SLEEP_BETWEEN_REQUESTS = 0.6

# retry 设置
MAX_RETRIES = 4
BACKOFF_BASE = 2.0          # 指数退避
BACKOFF_JITTER = 0.4        # 抖动，避免“同一时间一起重试”
RETRYABLE_HTTP_CODES = ("429", "500", "502", "503", "504")

LABEL_SET = {"neutral", "angry", "happy", "sad", "worried", "surprise"}

BASE_PROMPT = (
"You are given a video and a fixed emotion label set:\n"
"['neutral', 'angry', 'happy', 'sad', 'worried', 'surprise'].\n\n"

"Your task is NOT to always classify the emotion.\n"
"Instead, determine whether watching the video ONCE from start to end\n"
"is sufficient to confidently identify the DOMINANT emotion conveyed.\n\n"

"The dominant emotion is the overall emotional state that persists or\n"
"clearly stands out across the video, even if minor secondary emotions appear.\n\n"

"You may answer \"Yes\" ONLY if:\n"
"- The dominant emotion is clearly observable from facial expressions,\n"
"  tone of voice, behavior, or context.\n"
"- The cues are consistent and not contradictory.\n"
"- You do NOT need to rewatch any part of the video to resolve uncertainty.\n\n"

"You must answer \"No\" if:\n"
"- Emotional signals are weak, mixed, subtle, or conflicting.\n"
"- There is no clearly dominant emotion.\n"
"- You feel uncertain and would need additional viewing.\n\n"

"If the answer is \"Yes\", respond ONLY with the following JSON:\n\n"
"{\n"
'  "provide_answer_once": "Yes",\n'
'  "predicted_label": "<ONE label from the list>",\n'
'  "evidence": "<brief explanation based strictly on observable cues>"\n'
"}\n\n"

"If the answer is \"No\", respond ONLY with:\n\n"
'{ "provide_answer_once": "No" }\n\n'

"Rules:\n"
"- Output must be a valid JSON object.\n"
"- Do NOT include markdown.\n"
"- Do NOT include extra text.\n"
"- Use exactly the specified keys.\n"
"- Do NOT add additional fields.\n"
)

client = genai.Client(
    api_key=API_KEY,
    http_options={"base_url": BASE_URL},
)


# ============================
# 2. 工具函数
# ============================
def atomic_write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def normalize_llm_text(text: str) -> str:
    """去掉常见的 ```json ``` 包裹，并 strip。"""
    if not text:
        return ""
    t = text.strip()
    if t.startswith("```"):
        # 形如 ```json\n{...}\n``` 或 ```\n{...}\n```
        parts = t.split("```")
        if len(parts) >= 3:
            t = parts[1].strip()
            # 去掉可能存在的 "json" 头
            if t.lower().startswith("json"):
                t = t[4:].strip()
    return t.strip()


def try_parse_json(text: str):
    """尝试解析 JSON；失败返回 (None, err)"""
    t = normalize_llm_text(text)
    if not t:
        return None, "empty_text"
    try:
        return json.loads(t), None
    except Exception as e:
        return None, f"json_parse_error: {e}"


def is_success(parsed: dict) -> bool:
    """更严格地定义成功：必须是 JSON 且字段合法。"""
    if not isinstance(parsed, dict):
        return False
    if parsed.get("provide_answer_once") not in ("Yes", "No"):
        return False
    if parsed["provide_answer_once"] == "Yes":
        label = parsed.get("predicted_label")
        if label not in LABEL_SET:
            return False
        if not parsed.get("evidence"):
            return False
    return True


def should_retry(err_msg: str) -> bool:
    """根据异常文本判断是否值得重试（504/429 等）。"""
    if not err_msg:
        return False
    for code in RETRYABLE_HTTP_CODES:
        if code in err_msg:
            return True
    return False


def call_model_non_stream(video_bytes: bytes) -> tuple[str, dict | None]:
    """非流式调用：返回 (text, usage_dict_or_none)"""
    contents = types.Content(
        role="user",
        parts=[
            types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
            types.Part.from_text(text=BASE_PROMPT),
        ],
    )

    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=[contents],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",  # 更稳定拿 JSON
            temperature=0.1,
        ),
    )

    text = getattr(resp, "text", "") or ""

    usage_data = None
    um = getattr(resp, "usage_metadata", None)
    if um:
        usage_data = {
            "prompt_tokens": getattr(um, "prompt_token_count", 0),
            "output_tokens": getattr(um, "candidates_token_count", 0),
            "total_tokens": getattr(um, "total_token_count", 0),
        }

    return text, usage_data


# ============================
# 3. 加载视频列表 & 断点
# ============================
total_files_in_dir = len(list(VIDEO_DIR.glob("*.mp4")))
print(f"📊 Total MP4 files found in directory: {total_files_in_dir}")

all_videos = sorted(VIDEO_DIR.glob("*.mp4"))[:MAX_VIDEOS]
print(f"🎬 Target videos for inference: {len(all_videos)}")

results = []
processed_paths = set()

if OUTPUT_JSON.exists():
    try:
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        # 用“严格成功判定”来决定跳过
        for r in results:
            if r.get("video_path") and isinstance(r.get("parsed"), dict) and r.get("success") is True:
                processed_paths.add(r["video_path"])
        print(f"⏭️ Skipping {len(processed_paths)} already successful videos.")
    except Exception as e:
        print(f"⚠️ Failed to load existing JSON, will start fresh. Reason: {e}")
        results = []
        processed_paths = set()


# ============================
# 4. 推理主循环（非流式 + retry）
# ============================
print("\n🚀 Starting inference (NON-stream) via NUWA ...")

for video_path in tqdm(all_videos, desc="Gemini-3-Pro-Preview"):
    if str(video_path) in processed_paths:
        continue

    record = {
        "video_path": str(video_path),
        "video_name": video_path.name,
        "llm_answer": None,
        "parsed": None,
        "success": False,
        "usage": None,
        "error": None,
        "attempts": 0,
    }

    # 读视频
    try:
        with open(video_path, "rb") as f:
            video_bytes = f.read()
    except Exception as e:
        record["error"] = f"read_video_error: {e}"
        results.append(record)
        atomic_write_json(OUTPUT_JSON, results)
        continue

    # 重试循环
    for attempt in range(1, MAX_RETRIES + 1):
        record["attempts"] = attempt
        try:
            text, usage = call_model_non_stream(video_bytes)
            record["llm_answer"] = text.strip() if text else ""

            parsed, perr = try_parse_json(record["llm_answer"])
            record["parsed"] = parsed
            record["usage"] = usage

            if parsed is not None and is_success(parsed):
                record["success"] = True
                record["error"] = None
                break  # 成功就退出 retry
            else:
                record["error"] = perr or "invalid_schema_or_label"

                # 解析失败 / schema 不合法：一般重试 1-2 次就够
                # 这里也允许重试，但不会无限重试
                if attempt < MAX_RETRIES:
                    sleep_s = (BACKOFF_BASE ** (attempt - 1)) + random.uniform(0, BACKOFF_JITTER)
                    time.sleep(sleep_s)
                continue

        except Exception as e:
            msg = str(e)
            record["error"] = msg

            # 只对可重试错误重试
            if attempt < MAX_RETRIES and should_retry(msg):
                sleep_s = (BACKOFF_BASE ** (attempt - 1)) + random.uniform(0, BACKOFF_JITTER)
                time.sleep(sleep_s)
                continue
            else:
                break

    results.append(record)
    atomic_write_json(OUTPUT_JSON, results)
    time.sleep(SLEEP_BETWEEN_REQUESTS)

print("\n✅ All tasks finished!")
print(f"📁 Final results saved to: {OUTPUT_JSON}")
