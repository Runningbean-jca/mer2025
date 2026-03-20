import json
import os

# 1. 配置路径
base_video_path = "/archive/public_data/MER2025_2/sft_videos/"
json_path = "/workspace/jca/mer2025/SFT_model/data/SFTdata.json"
output_path = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs.json"

# 2. 读取并修改
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

for item in data:
    if "videos" in item:
        # 将相对路径拼接为绝对路径
        item["videos"] = [os.path.join(base_video_path, v) for v in item["videos"]]

# 3. 保存新文件
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"✅ 绝对路径转换完成，新文件保存在: {output_path}")
