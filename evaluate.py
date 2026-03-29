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
from dr_qwen.runtime import setup_distributed
from dr_qwen.trainer import evaluate
from dr_qwen.trainer import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a DR grading checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to a YAML/JSON config file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    parser.add_argument("--split", type=str, default=None, choices=["val", "test"], help="Split to evaluate.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.split:
        config.eval.split = args.split

    _, _, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    processor = build_processor(config)
    dataloaders = build_dataloaders(config, processor)
    loader_key = f"{config.eval.split}_loader"
    if loader_key not in dataloaders:
        raise ValueError(f"Split '{config.eval.split}' is not available in the loaded manifests.")

    backbone = build_backbone(config)
    backbone = apply_lora(backbone, config)
    model = DRQwenClassifier(backbone=backbone, config=config).to(device)
    load_checkpoint(model=model, optimizer=None, scheduler=None, checkpoint_path=args.checkpoint, strict=False)

    autocast_dtype = torch.bfloat16 if config.train.bf16 else torch.float16
    metrics, loss = evaluate(
        model=model,
        data_loader=dataloaders[loader_key],
        device=device,
        class_weights=dataloaders["class_weights"].to(device),
        num_classes=config.model.num_classes,
        tta_views=config.eval.tta_views,
        autocast_dtype=autocast_dtype,
    )
    if is_main_process():
        print(
            f"[eval:{config.eval.split}] loss={loss:.4f} qwk={metrics.qwk:.4f} "
            f"macro_f1={metrics.macro_f1:.4f} acc={metrics.accuracy:.4f}"
        )
        print("per_class_recall:", metrics.per_class_recall)
        print("confusion_matrix:", metrics.confusion_matrix)
    cleanup_distributed()


if __name__ == "__main__":
    main()
