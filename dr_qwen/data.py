from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import DistributedSampler
from torch.utils.data import Sampler
from torch.utils.data import WeightedRandomSampler

from .config import DataConfig, ExperimentConfig
from .losses import build_class_weights
from .preprocessing import FundusAugmentConfig
from .preprocessing import FundusEvalTransform
from .preprocessing import FundusTrainTransform
from .runtime import get_rank
from .runtime import get_world_size
from .runtime import is_distributed

import os

@dataclass
class DatasetItem:
    image_path: str
    label: int
    ordinal_target: list[int]
    patient_id: str | None = None
    eye_id: str | None = None


def _read_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(manifest_path)
    if manifest_path.suffix.lower() == ".csv":
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    if manifest_path.suffix.lower() == ".jsonl":
        rows = []
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    raise ValueError(f"Unsupported manifest format: {manifest_path}")


def _extract_optional(row: dict[str, Any], key: str | None) -> str | None:
    if not key:
        return None
    value = row.get(key)
    return None if value in {None, "", "null", "None"} else str(value)


class DRDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest_path: str | Path,
        data_config: DataConfig,
        image_size: int,
        prompt_template: str,
        is_train: bool,
    ) -> None:
        self.rows = _read_manifest(manifest_path)
        self.data_config = data_config
        self.prompt_template = prompt_template
        self.is_train = is_train
        augment_config = FundusAugmentConfig(
            crop_black_border=data_config.crop_black_border,
            horizontal_flip_prob=data_config.train_horizontal_flip_prob,
            rotation_degrees=data_config.train_rotation_degrees,
            brightness_jitter=data_config.train_brightness_jitter,
            contrast_jitter=data_config.train_contrast_jitter,
        )
        self.transform = (
            FundusTrainTransform(image_size=image_size, config=augment_config)
            if is_train
            else FundusEvalTransform(image_size=image_size, crop_black_border_enabled=data_config.crop_black_border)
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        label = int(row[self.data_config.label_column])
        image_path = str(row[self.data_config.image_column])
        image_root = self.data_config.image_root
        image_path = os.path.join(image_root, image_path + ".jpeg")
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print("An exception occured when opening", image_path)
        image = self.transform(image)
        ordinal_target = [int(label >= threshold) for threshold in range(1, 5)] # 构造ordinal target
        item = DatasetItem(
            image_path=image_path,
            label=label,
            ordinal_target=ordinal_target,
            patient_id=_extract_optional(row, self.data_config.patient_id_column),
            eye_id=_extract_optional(row, self.data_config.eye_id_column),
        )
        return {
            "image": image,
            "text": self.prompt_template,
            "label": item.label,
            "ordinal_target": item.ordinal_target,
            "image_path": item.image_path,
            "patient_id": item.patient_id,
            "eye_id": item.eye_id,
        }

    def class_counts(self, num_classes: int) -> list[int]:
        counts = [0 for _ in range(num_classes)]
        for row in self.rows:
            counts[int(row[self.data_config.label_column])] += 1
        return counts

    def sample_weights(self, num_classes: int) -> list[float]:
        counts = self.class_counts(num_classes)
        return [1.0 / max(counts[int(row[self.data_config.label_column])], 1) for row in self.rows]


class DistributedWeightedSampler(Sampler[int]):
    def __init__(
        self,
        weights: list[float],
        replacement: bool = True,
        seed: int = 42,
    ) -> None:
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.replacement = replacement
        self.seed = seed
        self.rank = get_rank()
        self.world_size = get_world_size()
        self.num_samples = (len(weights) + self.world_size - 1) // self.world_size
        self.total_size = self.num_samples * self.world_size
        self.epoch = 0

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights,
            self.total_size,
            replacement=self.replacement,
            generator=generator,
        ).tolist()
        rank_indices = indices[self.rank : self.total_size : self.world_size]
        return iter(rank_indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class DRCollator:
    def __init__(self, processor: Any, tta_views: int = 1) -> None:
        self.processor = processor
        self.tta_views = max(1, tta_views)

    def _build_prompt_texts(self, texts: list[str]) -> list[str]:
        if not hasattr(self.processor, "apply_chat_template"):
            return [f"<|vision_start|><|image_pad|><|vision_end|>{text}" for text in texts]

        prompt_texts: list[str] = []
        for text in texts:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": text},
                    ],
                }
            ]
            prompt_texts.append(
                self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        return prompt_texts

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        images = [item["image"] for item in batch]
        texts = [item["text"] for item in batch]
        prompt_texts = self._build_prompt_texts(texts)
        encoded = self.processor(
            text=prompt_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        encoded["ordinal_targets"] = torch.tensor([item["ordinal_target"] for item in batch], dtype=torch.float32)
        encoded["image_paths"] = [item["image_path"] for item in batch]
        encoded["patient_ids"] = [item["patient_id"] for item in batch]
        encoded["eye_ids"] = [item["eye_id"] for item in batch]

        if self.tta_views > 1:
            flipped_images = [image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for image in images]
            encoded["tta_inputs"] = [
                self.processor(text=prompt_texts, images=flipped_images, padding=True, return_tensors="pt")
            ]
        else:
            encoded["tta_inputs"] = []
        return encoded

def validate_group_leakage(
    train_dataset: DRDataset,
    eval_dataset: DRDataset,
    data_config: DataConfig,
) -> None:
    group_key = data_config.patient_id_column or data_config.eye_id_column
    if not group_key:
        return

    train_groups = {row[group_key] for row in train_dataset.rows if row.get(group_key)}
    eval_groups = {row[group_key] for row in eval_dataset.rows if row.get(group_key)}
    overlap = train_groups.intersection(eval_groups)
    if overlap:
        sample_overlap = sorted(overlap)[:10]
        raise ValueError(f"Detected train/val leakage on group '{group_key}': {sample_overlap}")


def _build_train_sampler(dataset: DRDataset, config: ExperimentConfig) -> Sampler[int] | None:
    if config.data.use_weighted_sampler:
        weights = dataset.sample_weights(config.model.num_classes) # [dataset_size], 权重采用 inverse class frequency
        if is_distributed():
            return DistributedWeightedSampler(weights=weights, seed=config.train.seed)
        return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
    if is_distributed():
        return DistributedSampler(dataset, shuffle=True)
    return None


def _build_eval_sampler(dataset: DRDataset) -> Sampler[int] | None:
    if is_distributed():
        return DistributedSampler(dataset, shuffle=False)
    return None


def _get_manifest(config: DataConfig, split: str) -> str:
    mapping = {
        "train": config.train_manifest,
        "val": config.val_manifest,
        "test": config.test_manifest,
    }
    manifest = mapping[split]
    if manifest is None:
        raise ValueError(f"Missing manifest for split: {split}")
    return manifest


def build_dataloaders(config: ExperimentConfig, processor: Any) -> dict[str, Any]:
    train_dataset = DRDataset(
        manifest_path=_get_manifest(config.data, "train"),
        data_config=config.data,
        image_size=config.model.image_size,
        prompt_template=config.model.prompt_template,
        is_train=True,
    )
    val_dataset = DRDataset(
        manifest_path=_get_manifest(config.data, "val"),
        data_config=config.data,
        image_size=config.model.image_size,
        prompt_template=config.model.prompt_template,
        is_train=False,
    )
    validate_group_leakage(train_dataset, val_dataset, config.data)

    train_sampler = _build_train_sampler(train_dataset, config) # trian_sampler的权重采用 inverse class frequency
    val_sampler = _build_eval_sampler(val_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.train_batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=config.train.dataloader_drop_last,
        collate_fn=DRCollator(processor=processor, tta_views=1),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.eval_batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=DRCollator(processor=processor, tta_views=config.eval.tta_views),
    )

    payload = {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "class_counts": train_dataset.class_counts(config.model.num_classes),
        "class_weights": build_class_weights( # 损失函数的类别权重使用'effective_num'方法
            class_counts=train_dataset.class_counts(config.model.num_classes),
            mode=config.data.ce_weight_mode, # "effective_num"
            effective_num_beta=config.data.effective_num_beta, # 0.9999
        ),
    }

    if config.data.test_manifest:
        test_dataset = DRDataset(
            manifest_path=_get_manifest(config.data, "test"),
            data_config=config.data,
            image_size=config.model.image_size,
            prompt_template=config.model.prompt_template,
            is_train=False,
        )
        payload["test_dataset"] = test_dataset
        payload["test_loader"] = DataLoader(
            test_dataset,
            batch_size=config.train.eval_batch_size,
            sampler=_build_eval_sampler(test_dataset),
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=DRCollator(processor=processor, tta_views=config.eval.tta_views),
        )
    return payload
