from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from tqdm.auto import tqdm

from .config import ExperimentConfig
from .metrics import ClassificationMetrics
from .metrics import compute_classification_metrics
from .runtime import barrier
from .runtime import gather_object
from .runtime import is_distributed
from .runtime import is_main_process
from .runtime import save_json


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DDP) else model


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if key == "tta_inputs":
            moved[key] = [_move_batch_to_device(item, device) for item in value]
        elif torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def _split_optimizer_groups(model: torch.nn.Module, config: ExperimentConfig) -> list[dict[str, Any]]:
    head_params = []
    lora_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "classifier" in name or "ordinal_head" in name:
            head_params.append(parameter)
        elif "lora_" in name:
            lora_params.append(parameter)
        else:
            head_params.append(parameter)

    groups = []
    if head_params:
        groups.append({
            "params": head_params,
            "lr": config.train.head_lr,
            "weight_decay": config.train.weight_decay,
        })
    if lora_params:
        groups.append({
            "params": lora_params,
            "lr": config.train.lora_lr,
            "weight_decay": config.train.weight_decay,
        })
    return groups


def _build_scheduler(optimizer: torch.optim.Optimizer, config: ExperimentConfig, total_steps: int):
    from transformers import get_cosine_schedule_with_warmup

    warmup_steps = math.ceil(total_steps * config.train.warmup_ratio)
    return get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )


def _extract_metric(metrics: ClassificationMetrics, name: str) -> float:
    value = getattr(metrics, name, None)
    if value is None:
        raise ValueError(f"Metric '{name}' is not available.")
    return float(value)


def _should_resume_optimizer_scheduler(config: ExperimentConfig) -> bool:
    return config.model.stage == 1


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    step: int,
    best_metric: float,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": _unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "step": step,
        "best_metric": best_metric,
    }
    torch.save(payload, output_path)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    _unwrap_model(model).load_state_dict(checkpoint["model"], strict=strict)
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint


def _build_loss_history() -> dict[str, list[dict[str, float | int]]]:
    return {"train": [], "val": []}


def _persist_loss_history(loss_dir: Path, history: dict[str, list[dict[str, float | int]]]) -> None:
    loss_dir.mkdir(parents=True, exist_ok=True)
    save_json(loss_dir / "loss_history.json", history)
    save_json(loss_dir / "train_loss.json", {"train": history["train"]})
    save_json(loss_dir / "val_loss.json", {"val": history["val"]})


def _plot_loss_history(loss_dir: Path, history: dict[str, list[dict[str, float | int]]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))

    train_history = history["train"]
    if train_history:
        train_x = [int(item["global_step"]) for item in train_history]
        train_y = [float(item["mean_epoch_loss"]) for item in train_history]
        plt.plot(train_x, train_y, label="mean_epoch_loss", linewidth=1.8)

    val_history = history["val"]
    if val_history:
        val_x = [int(item["global_step"]) for item in val_history]
        val_y = [float(item["val_loss"]) for item in val_history]
        plt.plot(val_x, val_y, label="val_loss", linewidth=1.8, marker="o")

    plt.xlabel("global_step")
    plt.ylabel("loss")
    plt.title("Training and Validation Loss")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_dir / "loss_curve.png", dpi=200)
    plt.close()


def _update_loss_artifacts(loss_dir: Path, history: dict[str, list[dict[str, float | int]]]) -> None:
    _persist_loss_history(loss_dir, history)
    _plot_loss_history(loss_dir, history)




def evaluate(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    class_weights: torch.Tensor,
    num_classes: int,
    tta_views: int = 1,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[ClassificationMetrics, float]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    local_labels: list[int] = []
    local_predictions: list[int] = []

    autocast_enabled = device.type == "cuda" and autocast_dtype is not None

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating model...", disable=not is_main_process()):
            batch = _move_batch_to_device(batch, device)
            base_inputs = {
                key: value
                for key, value in batch.items()
                if key not in {"labels", "ordinal_targets", "image_paths", "patient_ids", "eye_ids", "tta_inputs"}
            }
            labels = batch["labels"]
            ordinal_targets = batch["ordinal_targets"]
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                # Forward pass         
                output = model(
                    **base_inputs,
                    labels=labels,
                    ordinal_targets=ordinal_targets,
                    class_weights=class_weights,
                )
            probs = output.probs # shape: (batch_size, num_classes), num_classes=5 for DR grading
            if tta_views > 1:
                for tta_batch in batch["tta_inputs"][: tta_views - 1]:
                    tta_inputs = {key: value for key, value in tta_batch.items() if torch.is_tensor(value)}
                    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                        tta_output = model(**tta_inputs)
                    probs = probs + tta_output.probs
                probs = probs / tta_views

            predictions = probs.argmax(dim=-1) # shape: (batch_size,), predicted class indices
            batch_size = labels.size(0)
            total_loss += float(output.loss.item()) * batch_size
            total_examples += batch_size
            local_labels.extend(labels.detach().cpu().tolist())
            local_predictions.extend(predictions.detach().cpu().tolist())

    gathered_labels = []
    gathered_predictions = []
    for chunk in gather_object(local_labels):
        gathered_labels.extend(chunk)
    for chunk in gather_object(local_predictions):
        gathered_predictions.extend(chunk)

    mean_loss = total_loss / max(total_examples, 1)
    if is_distributed():
        # Gather loss and example counts from all processes
        loss_tensor = torch.tensor([total_loss, total_examples], dtype=torch.float64, device=device)
        torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.SUM)
        mean_loss = float(loss_tensor[0].item() / max(loss_tensor[1].item(), 1.0))

    metrics = compute_classification_metrics(
        labels=gathered_labels,
        predictions=gathered_predictions,
        num_classes=num_classes,
    )
    return metrics, mean_loss


def train(
    model: torch.nn.Module,
    dataloaders: dict[str, Any],
    config: ExperimentConfig,
    device: torch.device,
) -> dict[str, Any]:
    train_loader = dataloaders["train_loader"]
    val_loader = dataloaders["val_loader"]
    class_weights = dataloaders["class_weights"].to(device)
    optimizer = AdamW(_split_optimizer_groups(model, config)) # Use AdamW optimizer with parameter groups for head and LoRA parameters
    total_steps_per_epoch = math.ceil(len(train_loader) / config.train.gradient_accumulation_steps)
    total_training_steps = total_steps_per_epoch * config.train.epochs
    scheduler = _build_scheduler(optimizer, config, total_training_steps)

    if config.train.resume_from_checkpoint: # continue from checkpoint, stated in stage1_dr_qwen.yaml
        resume_optimizer_scheduler = _should_resume_optimizer_scheduler(config)
        if is_main_process():
            resume_mode = "model+optimizer+scheduler" if resume_optimizer_scheduler else "model-only"
            print(
                f"[resume] loading checkpoint from {config.train.resume_from_checkpoint} "
                f"with mode={resume_mode}"
            )
        load_checkpoint(
            model=model,
            optimizer=optimizer if resume_optimizer_scheduler else None,
            scheduler=scheduler if resume_optimizer_scheduler else None,
            checkpoint_path=config.train.resume_from_checkpoint,
            map_location="cpu",
            strict=False,
        )

    train_model = model
    if is_distributed():
        train_model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )

    best_metric = float("-inf") if config.train.greater_is_better else float("inf")
    best_payload: dict[str, Any] | None = None
    patience = 0
    global_step = 0
    output_dir = Path(config.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_dir = output_dir / "loss"
    loss_history = _build_loss_history()
    if is_main_process():
        loss_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "resolved_config.json", asdict(config))
    autocast_dtype = torch.bfloat16 if config.train.bf16 else torch.float16 # 优先使用bfloat16

    epoch_iterator = tqdm(
        range(config.train.epochs),
        desc="Training Epochs",
        disable=not is_main_process(),
    )
    for epoch in epoch_iterator:
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        train_model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        epoch_examples = 0
        start_time = time.time()

        for step, batch in enumerate(train_loader, start=1):
            batch = _move_batch_to_device(batch, device) # batch: ???
            model_inputs = {
                key: value
                for key, value in batch.items()
                if key not in {"labels", "ordinal_targets", "image_paths", "patient_ids", "eye_ids", "tta_inputs"}
            }

            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                # Forward pass with mixed precision if using CUDA
                output = train_model(
                    **model_inputs,
                    labels=batch["labels"],
                    ordinal_targets=batch["ordinal_targets"],
                    class_weights=class_weights,
                )
                loss = output.loss / config.train.gradient_accumulation_steps

            loss.backward() # Backpropagation with loss scaled by gradient accumulation steps
            batch_size = batch["labels"].size(0)
            epoch_loss += float(output.loss.item()) * batch_size
            epoch_examples += batch_size

            if step % config.train.gradient_accumulation_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), config.train.max_grad_norm)
                optimizer.step()
                scheduler.step() # Update learning rate scheduler
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if is_main_process() and global_step % config.train.log_every_n_steps == 0:
                    elapsed = time.time() - start_time
                    mean_epoch_loss = epoch_loss / max(epoch_examples, 1)
                    print(
                        f"[train] epoch={epoch + 1} step={global_step} "
                        f"loss={mean_epoch_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"elapsed={elapsed:.1f}s"
                    )
                    loss_history["train"].append(
                        {
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "mean_epoch_loss": mean_epoch_loss,
                        }
                    )
                    _update_loss_artifacts(loss_dir, loss_history)

        # Evaluation after each epoch
        metrics, val_loss = evaluate(
            model=train_model,
            data_loader=val_loader,
            device=device,
            class_weights=class_weights,
            num_classes=config.model.num_classes,
            tta_views=config.eval.tta_views,
            autocast_dtype=autocast_dtype,
        )
        current_metric = _extract_metric(metrics, config.train.metric_for_best_model) # 使用qwk作为最优模型的评判标准
        improved = current_metric > best_metric if config.train.greater_is_better else current_metric < best_metric

        if is_main_process():
            print(
                f"[eval] epoch={epoch + 1} loss={val_loss:.4f} "
                f"qwk={metrics.qwk:.4f} macro_f1={metrics.macro_f1:.4f} acc={metrics.accuracy:.4f}"
            )
            metrics_payload = asdict(metrics)
            metrics_payload["val_loss"] = val_loss
            save_json(output_dir / f"metrics_epoch_{epoch + 1}.json", metrics_payload)
            loss_history["val"].append(
                {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "val_loss": val_loss,
                }
            )
            _update_loss_artifacts(loss_dir, loss_history)

        if improved:
            best_metric = current_metric
            patience = 0
            best_payload = {
                "epoch": epoch + 1,
                "metric": current_metric,
                "metrics": asdict(metrics),
                "val_loss": val_loss,
            }
            if is_main_process() and config.train.save_every_eval:
                save_checkpoint(
                    model=train_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch + 1,
                    step=global_step,
                    best_metric=best_metric,
                    output_path=output_dir / "best.pt",
                )
        else:
            patience += 1

        barrier()
        if patience >= config.train.early_stopping_patience:
            if is_main_process():
                print(f"[train] early stopping triggered at epoch {epoch + 1}.")
            break

    if is_main_process() and best_payload is not None:
        save_json(output_dir / "best_metrics.json", best_payload)
    return best_payload or {}


