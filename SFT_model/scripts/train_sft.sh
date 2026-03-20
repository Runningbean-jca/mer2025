#!/bin/bash

set -e

echo "=========================================="
echo " MER2025 SFT Training (Qwen2.5-Omni-3B) "
echo "=========================================="

# ================================
# 1. 路径定义 (Paths)
# ================================
PROJECT_ROOT=/workspace/jca/mer2025
SFT_ROOT=${PROJECT_ROOT}/SFT_model
LLAMA_FACTORY=${PROJECT_ROOT}/LLaMA-Factory

CONFIG_FILE=${SFT_ROOT}/configs/sft_lora.yaml
LOG_DIR=${SFT_ROOT}/logs

mkdir -p ${LOG_DIR}
LOG_FILE=${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log

echo "Config file: ${CONFIG_FILE}"
echo "Log file: ${LOG_FILE}"

# ================================
# 2. GPU 配置 (GPU Config)
# ================================
# 使用你指定的空闲卡 4,5,6,7
export CUDA_VISIBLE_DEVICES=0,1,2,3
NUM_GPUS=4

# ================================
# WandB 配置
# ================================
export WANDB_API_KEY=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
export WANDB_PROJECT="mer2025-qwen-omni"   # 2. 设置项目名称（方便在网页端查找）
export WANDB_RUN_ID="mer2025-sft-v1"    # 3. 设置运行名称（对应 YAML 里的 run_name）
export WANDB_MODE=online       # 4. 强制 WandB 使用在线模式

# ================================
# 3. 环境隔离与路径 (Environment)
# ================================
export PYTHONNOUSERSITE=1
export DISABLE_VERSION_CHECK=1
export PYTHONPATH=${LLAMA_FACTORY}/src:$PYTHONPATH
export TOKENIZERS_PARALLELISM=false
# 强制 Python 不缓存输出，确保 tee 能实时在终端显示日志
export PYTHONUNBUFFERED=1

# 打印当前的 Python 路径确认环境
echo "Using Python: $(which python)"
echo "------------------------------------------"
nvidia-smi
echo "------------------------------------------"

# ================================
# 4. 启动分布式训练 (Start Training)
# ================================
echo "Starting Distributed SFT training on ${NUM_GPUS} GPUs..."

# 1. 修正了 ython -> python
# 2. 修改了 master_port 防止与他人冲突
# 3. 删除了 nohup ... & ... wait 逻辑，改用直接运行。
# 建议：在终端输入 `tmux` 开启一个新会话，然后运行此脚本。
# 这样你可以直接看到进度条，即使断开 SSH 任务也不会停止。

python -m torch.distributed.run \
    --nproc_per_node=${NUM_GPUS} \
    --master_port=25001 \
    -m llamafactory.launcher ${CONFIG_FILE} 2>&1 | tee ${LOG_FILE}

echo "=========================================="
echo " Training Finished! "
echo " Time: $(date)"
echo "=========================================="
