# import json

# # 定义文件路径
# input_file = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs.json"
# output_file_23 = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs_23.json"
# output_file_2 = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs_2.json"

# def filter_sft_data():
#     # 1. 读取原始数据
#     print(f"正在读取文件: {input_file}")
#     with open(input_file, 'r', encoding='utf-8') as f:
#         data = json.load(f)
    
#     total_count = len(data)
#     print(f"原始数据总条数: {total_count}")

#     data_le_3 = [] # 视频数 <= 3
#     data_le_2 = [] # 视频数 <= 2

#     # 2. 遍历并筛选
#     for item in data:
#         # 获取视频列表长度，如果没有 videos 键则默认为 0
#         video_count = len(item.get("videos", []))
        
#         # 筛选视频数 <= 3 的数据
#         if video_count <= 3:
#             data_le_3.append(item)
            
#         # 筛选视频数 <= 2 的数据
#         if video_count <= 2:
#             data_le_2.append(item)

#     # 3. 保存视频数 <= 3 的文件
#     with open(output_file_23, 'w', encoding='utf-8') as f:
#         json.dump(data_le_3, f, indent=2, ensure_ascii=False)
    
#     # 4. 保存视频数 <= 1 的文件
#     with open(output_file_2, 'w', encoding='utf-8') as f:
#         json.dump(data_le_2, f, indent=2, ensure_ascii=False)

#     # 5. 输出统计结果
#     print("\n" + "="*40)
#     print(f"筛选完成报告:")
#     print(f"- 视频数量 <= 3 的条数: {len(data_le_3)}")
#     print(f"  保存至: {output_file_23}")
#     print(f"- 视频数量 <= 2 的条数: {len(data_le_2)}")
#     print(f"  保存至: {output_file_2}")
#     print("="*40)

# if __name__ == "__main__":
#     filter_sft_data()

import json
import re
import random
import os
from collections import Counter

# ================= 配置路径 =================
input_file = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs.json"
test_output = "/workspace/jca/mer2025/SFT_model/data/test_data.json"
train_output_23 = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs_23.json"
train_output_2 = "/workspace/jca/mer2025/SFT_model/data/SFTdata_abs_2.json"

def extract_label(text):
    """从文本中解析 <answer> 内容 """
    match = re.search(r"<answer>(.*?)</answer>", text)
    if match:
        return match.group(1).strip()
    return "unknown"

def process_data():
    # 1. 读取原始数据
    print(f"开始读取原始文件: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    total_count = len(all_data)
    print(f"原始数据总条数: {total_count}")

    # 2. 统计视频数量分布并分类
    # key: 视频数, value: 对应数据的索引列表
    groups = {1: [], 2: [], 3: [], 4: [], 5: []} # 5代表 >= 5
    
    for idx, item in enumerate(all_data):
        v_count = len(item.get("videos", []))
        if v_count >= 5:
            groups[5].append(idx)
        elif v_count >= 1:
            groups[v_count].append(idx)
        else:
            # 兼容处理视频数为0的情况（如果有的话）
            pass

    # 输出统计量
    print("\n[视频数量分布统计]")
    for k in range(1, 5):
        print(f"视频数为 {k} 的数量: {len(groups[k])}")
    print(f"视频数 >= 5 的数量: {len(groups[5])}")

    # 3. 筛选测试集索引
    # 目标：凑够 150 条。规则：先拿 >= 4 的，不够再从 < 4 的里面随机抽
    heavy_indices = groups[4] + groups[5]
    light_indices = groups[1] + groups[2] + groups[3]
    
    test_indices = []
    if len(heavy_indices) >= 150:
        test_indices = random.sample(heavy_indices, 150)
    else:
        test_indices = heavy_indices # 全部纳入
        needed = 150 - len(test_indices)
        if needed > len(light_indices):
            print(f"警告：即便包含全部数据，也无法凑够 150 条。当前最多只有 {len(all_data)} 条。")
            test_indices += light_indices
        else:
            test_indices += random.sample(light_indices, needed)
    
    # 4. 生成 test_data.json 并转换格式
    test_data_converted = []
    test_set_indices = set(test_indices) # 用于后续排除

    for idx in test_indices:
        item = all_data[idx]
        first_video = item["videos"][0] if item["videos"] else ""
        
        # 获取最后一条消息的 content
        last_content = item["messages"][-1]["content"]
        label = extract_label(last_content)
        
        test_data_converted.append({
            "video": first_video,
            "label": label
        })

    with open(test_output, 'w', encoding='utf-8') as f:
        json.dump(test_data_converted, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 测试集已生成: {len(test_data_converted)} 条 -> {test_output}")

    # 5. 生成剩余训练集 (SFTdata_abs_23.json 和 SFTdata_abs_2.json)
    # 排除掉被选为测试集的索引
    remaining_data = [all_data[i] for i in range(total_count) if i not in test_set_indices]
    
    data_le_3 = [] # 视频数 <= 3
    data_le_2 = [] # 视频数 <= 2

    for item in remaining_data:
        v_count = len(item.get("videos", []))
        if v_count <= 3:
            data_le_3.append(item)
        if v_count <= 2:
            data_le_2.append(item)

    # 保存训练子集
    with open(train_output_23, 'w', encoding='utf-8') as f:
        json.dump(data_le_3, f, indent=2, ensure_ascii=False)
    
    with open(train_output_2, 'w', encoding='utf-8') as f:
        json.dump(data_le_2, f, indent=2, ensure_ascii=False)

    print(f"\n[训练集生成报告]")
    print(f"- 排除测试集后的剩余总数: {len(remaining_data)}")
    print(f"- 视频数 <= 3 的训练集条数: {len(data_le_3)} -> {train_output_23}")
    print(f"- 视频数 <= 2 的训练集条数: {len(data_le_2)} -> {train_output_2}")

if __name__ == "__main__":
    # 设置随机种子保证可重复性（可选）
    # random.seed(42)
    process_data()