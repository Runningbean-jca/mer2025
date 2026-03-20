import json
from transformers import AutoProcessor
import torch

model_path = "/models/Qwen2.5-Omni-3B"
json_path = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs.json"

processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

with open(json_path, 'r') as f:
    data = json.load(f)

print(f"正在全量扫描 {len(data)} 条数据的视频内容...")
for idx, item in enumerate(data):
    v_list = item.get("videos", [])
    for v_path in v_list:
        try:
            # 修正点：显式传递 images=None，并且 videos 嵌套层级要对
            # Qwen2-VL 期望的格式是 [[path1, path2], [path3]]
            processor.image_processor.preprocess(images=None, videos=[[v_path]], return_tensors="pt")
        except Exception as e:
            # 如果这里报了 "need at least one array to stack"，那就是找到了真正的“炸弹”
            print(f"\n🔥 发现炸弹！数据索引: {idx}")
            print(f"路径: {v_path}")
            print(f"报错详情: {e}")
