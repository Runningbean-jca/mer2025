import json
import os
import shutil
from tqdm import tqdm

# ================= 配置路径 =================
# 你的 SFT 数据文件（已经是绝对路径版）
JSON_PATH = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs.json"
# 目标文件夹（SFT 训练时读取的地方）
TARGET_BASE = "/archive/public_data/MER2025_2/sft_videos"
# 源文件夹（7000多条原始视频存放处）
SOURCE_BASE = "/archive/public_data/MER2025_2/train_data"
# 输出的最终干净 JSON
OUTPUT_JSON = "/workspace/jca/mer2025/SFT_model/data/SFTdata_final.json"

def sync_missing_videos():
    # 1. 加载 JSON 数据
    print(f"正在读取数据集: {JSON_PATH}")
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. 对原始 train_data 建立快速索引 (文件名 -> 完整物理路径)
    # 因为 train_data 很大，这样做只需扫描一次磁盘，速度极快
    print(f"正在扫描原始库 {SOURCE_BASE} (约7000+文件) 建立搜索索引...")
    source_index = {}
    for root, _, files in os.walk(SOURCE_BASE):
        for file in files:
            if file.endswith(('.mp4', '.mkv', '.avi', '.ts')):
                # 存入文件名。注意：如果不同目录下有同名文件，后者会覆盖前者
                source_index[file] = os.path.join(root, file)
    print(f"索引建立完成，源库可用视频共: {len(source_index)} 个")

    # 3. 遍历检查并补全
    print("正在核对 SFT 视频完整性并自动补全...")
    final_data = []
    total_missing = 0
    fixed_count = 0
    not_found_count = 0

    for item in tqdm(data):
        videos = item.get("videos", [])
        is_current_item_valid = True
        
        for v_path in videos:
            if not os.path.exists(v_path):
                total_missing += 1
                filename = os.path.basename(v_path)
                
                # 在源库索引中查找
                if filename in source_index:
                    src_file = source_index[filename]
                    # 确保目标子文件夹存在 (处理 path/to/video.mp4 结构)
                    os.makedirs(os.path.dirname(v_path), exist_ok=True)
                    
                    try:
                        # 执行复制操作
                        shutil.copy2(src_file, v_path)
                        fixed_count += 1
                    except Exception as e:
                        print(f"\n❌ 复制失败 {filename}: {e}")
                        is_current_item_valid = False
                else:
                    # 源库里也没有，这属于彻底丢失
                    print(f"\n🚨 彻底找不到视频: {filename} (源库 {SOURCE_BASE} 亦不存在)")
                    is_current_item_valid = False
                    not_found_count += 1
        
        # 只有该条数据的所有视频都齐全了，才放入最终 JSON
        if is_current_item_valid:
            final_data.append(item)

    # 4. 写入最终 JSON
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)

    # 5. 打印报告
    print("\n" + "="*50)
    print("补全任务报告:")
    print(f"- 原始 JSON 条数: {len(data)}")
    print(f"- 累计检测到视频缺失次数: {total_missing}")
    print(f"- 成功从源库找回并补全: {fixed_count}")
    print(f"- 彻底找不回的视频数: {not_found_count}")
    print(f"- 最终输出可用 JSON 条数: {len(final_data)}")
    print(f"- 文件保存至: {OUTPUT_JSON}")
    print("="*50)

if __name__ == "__main__":
    sync_missing_videos()
