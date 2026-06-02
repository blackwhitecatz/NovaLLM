"""
将训练保存的 .pth 权重转换为 HuggingFace transformers 格式，
使其能被 lm_eval / transformers / vllm 等工具直接加载。
"""
import argparse
import os
import torch
from transformers import AutoTokenizer
from model.novalm_model import NovaLMConfig, NovaLMForCausalLM

MODEL_CONFIGS = {
    "26M":  dict(hidden_size=512,  num_hidden_layers=8,  use_moe=False),
    "64M":  dict(hidden_size=768,  num_hidden_layers=8,  use_moe=False),
    "104M": dict(hidden_size=768,  num_hidden_layers=16, use_moe=False),
    "145M": dict(hidden_size=640,  num_hidden_layers=8,  use_moe=True),
    "198M": dict(hidden_size=768,  num_hidden_layers=8,  use_moe=True),
}


def convert(pth_path: str, model_size: str, output_dir: str):
    if model_size not in MODEL_CONFIGS:
        raise ValueError(f"未知模型规模: {model_size}，可选: {list(MODEL_CONFIGS.keys())}")

    cfg = MODEL_CONFIGS[model_size]
    config = NovaLMConfig(**cfg)

    model = NovaLMForCausalLM(config)
    state_dict = torch.load(pth_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer = AutoTokenizer.from_pretrained(".")
    tokenizer.save_pretrained(output_dir)

    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"转换完成: {params:.1f}M 参数 -> {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NovaLM torch -> transformers 转换")
    parser.add_argument("--pth_path",     type=str, required=True,  help=".pth 权重文件路径")
    parser.add_argument("--model_size",   type=str, required=True,  help="模型规模: 26M/64M/104M/145M/198M")
    parser.add_argument("--output_dir",   type=str, default="./hf_model", help="输出目录")
    args = parser.parse_args()
    convert(args.pth_path, args.model_size, args.output_dir)
