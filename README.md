# NovaLM

从零实现的 Decoder-Only Transformer 大语言模型训练与对齐系统，架构对齐 Qwen3 生态。

## 特性

- 纯 PyTorch 实现 Decoder-Only Transformer，集成 RMSNorm Pre-norm、RoPE（YaRN 外推）、GQA、SwiGLU、KV-Cache、Flash Attention
- 完整五阶段训练管线：Pretrain → SFT → LoRA → DPO → PPO/GRPO
- MoE 稀疏扩展：Top-K 软门控路由 + 共享专家 + 序列级负载均衡损失
- 支持 DDP 多卡训练、混合精度（bfloat16/fp16）、梯度累积、断点续训
- 兼容 HuggingFace 生态：继承 PreTrainedModel / GenerationMixin，一键导出 transformers 格式
- 64M Dense 模型在 C-Eval / CMMLU 上分别取得 24.89 / 25.38，以 1/5.6 参数量超越 GPT-2-medium（360M）

## 模型配置

| Model | Params | dim | layers | MoE |
|-------|--------|-----|--------|-----|
| 26M | 26M | 512 | 8 | No |
| 64M | 64M | 768 | 8 | No |
| 104M | 104M | 768 | 16 | No |
| 198M MoE | 198M (act 64M) | 768 | 8 | 4 experts / top-2 |

## 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- NVIDIA GPU（推荐 8GB+ 显存）

```bash
pip install torch transformers datasets swanlab
```

### 训练

```bash
cd trainer

# 预训练
python train_pretrain.py

# 指令微调
python train_full_sft.py

# LoRA 微调（可选）
python train_lora.py

# DPO 偏好对齐（可选）
python train_dpo.py

# PPO 强化学习对齐（可选）
python train_ppo.py

# GRPO 组内标准化对齐（可选）
python train_grpo.py
```

多卡训练：

```bash
torchrun --nproc_per_node N train_pretrain.py
```

### 推理

```bash
# 命令行对话
python eval.py --weight full_sft

# 或转换为 HuggingFace 格式后加载
python convert_model.py --pth_path out/full_sft_768.pth --model_size 64M --output_dir ./hf_model
```

## 项目结构

```
├── model/
│   ├── novalm_model.py    # 模型架构定义
│   ├── model_lora.py       # LoRA 参数高效微调
│   ├── tokenizer.json      # 分词器词表
│   └── tokenizer_config.json
├── dataset/
│   └── lm_dataset.py       # 四阶段数据集类
├── trainer/
│   ├── trainer_utils.py    # 训练工具函数
│   ├── train_pretrain.py   # 预训练
│   ├── train_full_sft.py   # 全量监督微调
│   ├── train_lora.py       # LoRA 微调
│   ├── train_dpo.py        # DPO 偏好优化
│   ├── train_ppo.py        # PPO 近端策略优化
│   └── train_grpo.py       # GRPO 组内标准化优化
├── convert_model.py        # .pth → HuggingFace 格式转换
├── eval.py                 # 命令行推理与对话
└── main.py
```

## 致谢

本项目训练代码结构参考了 [MokioMind](https://github.com/Wood-Q/MokioMind) 项目，感谢原作者的贡献。
