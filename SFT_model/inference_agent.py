#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

from tqdm import tqdm
from vllm import LLM, SamplingParams

# ==========================================
# 0. 外部工具导入 (请确保路径下有这些工具)
# ==========================================
# temporal_grounding 预期返回: [(start_sec, end_sec, score), ...]
# crop_video_segment 预期返回: 裁切后的视频物理路径 (str)
from tools.temporal_grounding_tool import temporal_grounding
from tools.cropping_tool import crop_video_segment

# ==========================================
# 1. 提示词定义 (严格对齐 SFT 训练数据)
# ==========================================

# 1.1 系统提示词：包含工具定义的 XML 结构
SYSTEM_PROMPT = """You are a helpful assistant.

# Tools
You should call tools whenever additional visual evidence is needed to make a reliable decision.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"video_search_tool","description":"Retrieve a relevant temporal clip from a video based on a natural language query describing observable visual evidence.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"A description of the video moment to inspect."}},"required":["query"]}}}
</tools>

For the function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

# 1.2 第一轮 User Prompt：包含任务、类别定义和格式约束
FIRST_TURN_PROMPT_TEMPLATE = """Predict the emotion expressed in this video. The label must be one of the predefined emotion categories: [neutral, happy, sad, worried, angry, surprise]. Answer with the label directly. Think in the mind first, and then decide whether to call tools one or more times OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools are needed) OR <answer>...</answer> (if no tools needed) ."""

# 1.3 后续轮次 User Prompt：简化的触发指令（对齐 SFT 数据中的第二轮 User 内容）
SUBSEQUENT_TURN_PROMPT_TEMPLATE = """Think in the mind first, and then decide whether to call tools one or more times OR provide final answer. Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools are needed) OR <answer>...</answer> (if no tools needed) ."""


# ==========================================
# 2. 核心辅助函数
# ==========================================

def extract_tool_call(text: str) -> Dict[str, Any]:
    """精准解析 <tool_call> 标签内的内容"""
    pattern = r"<tool_call>(.*?)</tool_call>"
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return None
    try:
        clean_json = match.group(1).strip()
        # 处理可能的 markdown 代码块标记
        clean_json = re.sub(r"```json\n?|```", "", clean_json)
        return json.loads(clean_json)
    except Exception as e:
        print(f"⚠️ JSON 解析失败: {e}")
        return None


def extract_answer(text: str) -> str:
    """提取最终答案"""
    pattern = r"<answer>(.*?)</answer>"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def build_vllm_content(text: str, video_path: str) -> List[Dict[str, Any]]:
    """
    构建 vLLM 认可的消息字典列表。
    注意：视频在前，文本在后，完美模拟 <video>\nText 的 SFT 布局
    """
    return [
        {"type": "video", "video": video_path},
        {"type": "text", "text": "\n" + text}  # 加换行符对齐 SFT 数据的习惯
    ]


# ==========================================
# 3. Agent 推理主逻辑
# ==========================================

def run_agent_inference(args):
    # 初始化 vLLM 引擎
    print(f"📦 正在加载模型: {args.model_path}")
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        # 核心：允许单条 Prompt 包含多个视频（原始+片段）
        limit_mm_per_prompt={"video": 5},
        gpu_memory_utilization=0.85,  # 为工具预留一点显存
    )

    sampling_params = SamplingParams(
        temperature=0,  # 验证阶段使用 Greedy Search 保证确定性
        max_tokens=args.max_new_tokens,
        stop=["</tool_call>", "<tool_response>"]
    )

    # 加载测试数据 (JSONL 格式：{"video": "...", "question": "..."})
    with open(args.data_path, "r", encoding='utf-8') as f:
        dataset = [json.loads(line) for line in f]

    all_results = []

    for idx, sample in enumerate(tqdm(dataset, desc="Processing Agent Tasks")):
        original_video_path = sample["video"]
        # 如果 question 为空，则使用默认的 FIRST_TURN_PROMPT
        question_text = sample.get("question", FIRST_TURN_PROMPT_TEMPLATE)

        # 初始对话上下文
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        # 过程追踪
        trace = []
        final_pred = "FAILED"

        # 开启多轮思考-观察循环
        for turn in range(args.max_turns):
            # 1. 确定本轮 User 的输入内容
            if turn == 0:
                # 第一轮：原始视频 + 完整任务描述
                content = build_vllm_content(question_text, original_video_path)
            else:
                # 后续轮次：反馈工具结果 + 触发指令 (SUBSEQUENT_TURN_PROMPT)
                # 使用上一次迭代产生的 clip_path
                obs_text = f"Observation from video_search_tool: Found the relevant clip you requested.\n{SUBSEQUENT_TURN_PROMPT_TEMPLATE}"
                content = build_vllm_content(obs_text, last_clip_path)

            messages.append({"role": "user", "content": content})

            # 2. 模型生成
            outputs = llm.chat(messages, sampling_params)
            response_text = outputs[0].outputs[0].text
            messages.append({"role": "assistant", "content": response_text})

            print(f"\n[Sample {idx}] Turn {turn} Output:\n{response_text}")

            # 3. 解析模型决策
            if "<tool_call>" in response_text:
                tool_call = extract_tool_call(response_text)
                if tool_call and tool_call["name"] == "video_search_tool":
                    query = tool_call["arguments"].get("query", "")

                    # --- 执行真实工具链 ---
                    print(f"🛠️  执行工具: 定位并裁剪视频，Query: '{query}'")
                    windows = temporal_grounding(query, original_video_path)

                    if windows:
                        t_start, t_end, conf = windows[0]  # 取置信度最高的窗口
                        last_clip_path = crop_video_segment(
                            video_name=original_video_path,
                            time_window=(t_start, t_end),
                            step_id=turn
                        )
                    else:
                        # 工具未找到结果时的保底
                        last_clip_path = original_video_path
                else:
                    break  # 解析工具格式失败，跳出

            elif "<answer>" in response_text:
                final_pred = extract_answer(response_text)
                break  # 获得答案，结束

            else:
                # 模型可能直接输出了答案但没带标签 (SFT 不够彻底的情况)
                final_pred = response_text
                break

        # 4. 收集结果
        all_results.append({
            "sample_id": idx,
            "video": original_video_path,
            "pred": final_pred,
            "history": messages
        })

    # 5. 保存推理轨迹
    os.makedirs(args.save_dir, exist_ok=True)
    out_file = os.path.join(args.save_dir, "agent_results.jsonl")
    with open(out_file, "w", encoding='utf-8') as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ 推理完成！轨迹已存入: {out_file}")


# ==========================================
# 4. 入口参数
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="SFT Checkpoint 路径")
    parser.add_argument("--data_path", type=str, required=True, help="测试数据 JSONL")
    parser.add_argument("--save_dir", type=str, default="./results")
    parser.add_argument("--max_turns", type=int, default=3, help="允许 Agent 调用的最大轮数")
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--max_new_tokens", type=int, default=1024)

    args = parser.parse_args()

    # 强制开启环境隔离，确保使用 Conda 环境内的包
    os.environ["PYTHONNOUSERSITE"] = "1"

    run_agent_inference(args)
