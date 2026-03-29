from __future__ import annotations

import argparse

import torch

from dr_qwen.config import load_config
from dr_qwen.data import build_dataloaders
from dr_qwen.lora import apply_lora
from dr_qwen.modeling import DRQwenClassifier
from dr_qwen.modeling import build_backbone
from dr_qwen.modeling import build_processor
from dr_qwen.runtime import cleanup_distributed
from dr_qwen.runtime import is_main_process
from dr_qwen.runtime import seed_everything
from dr_qwen.runtime import setup_distributed
from dr_qwen.trainer import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3.5-0.8B for DR grading.")
    parser.add_argument("--config", type=str, required=True, help="Path to a YAML/JSON config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args() # Parse command-line arguments
    config = load_config(args.config) # Load the configuration from the specified YAML/JSON file.
    _, _, local_rank = setup_distributed()
    seed_everything(config.train.seed)

    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    processor = build_processor(config)
    dataloaders = build_dataloaders(config, processor)
    backbone = build_backbone(config)
    backbone = apply_lora(backbone, config)
    model = DRQwenClassifier(backbone=backbone, config=config).to(device)

    best_payload = train(model=model, dataloaders=dataloaders, config=config, device=device)
    if is_main_process():
        print("[done] best payload:", best_payload)
    cleanup_distributed() # Clean up distributed training resources if necessary


if __name__ == "__main__":
    main()
