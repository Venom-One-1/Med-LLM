# DR Qwen Fine-Tuning

This project fine-tunes the local multimodal `Qwen3.5-0.8B` checkpoint for 5-class diabetic retinopathy grading.

## Features

- Pure image-to-grade inference for `DR 0-4`
- Qwen language-side feature refinement over fused image tokens
- `weighted CE + ordinal BCE` multi-task training
- Stage-wise LoRA adaptation for language and late visual blocks
- Retina-friendly preprocessing with black-border cropping, aspect-preserving resize, and square padding
- Validation metrics including `QWK`, `Macro-F1`, confusion matrix, and adjacent-grade error rate
- Optional `2-view` TTA for evaluation

## Expected Data Format

Training and validation manifests should be `csv` or `jsonl` files with at least:

- `image_path`
- `label`

Optional fields:

- `patient_id`
- `eye_id`

Example CSV:

```csv
image_path,label,patient_id,eye_id
data/train/0001.jpg,0,p001,left
data/train/0002.jpg,2,p002,right
```

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Update the example config under [configs/stage1_dr_qwen.yaml](/d:/model/configs/stage1_dr_qwen.yaml) and point it at your dataset manifests.

3. Train stage 1:

```bash
torchrun --nproc_per_node=2 train.py --config configs/stage1_dr_qwen.yaml
```

4. Train stage 2 from the best stage 1 checkpoint:

```bash
torchrun --nproc_per_node=2 train.py --config configs/stage2_dr_qwen.yaml
```

5. Evaluate with TTA:

```bash
python evaluate.py --config configs/stage2_dr_qwen.yaml --checkpoint outputs/stage2/best.pt --split val
```

## Project Layout

- [dr_qwen/config.py](/d:/model/dr_qwen/config.py): config loading and defaults
- [dr_qwen/data.py](/d:/model/dr_qwen/data.py): dataset, transforms, samplers, collators
- [dr_qwen/modeling.py](/d:/model/dr_qwen/modeling.py): Qwen classification wrapper and pooling logic
- [dr_qwen/trainer.py](/d:/model/dr_qwen/trainer.py): training loop, evaluation loop, checkpointing
- [train.py](/d:/model/train.py): training entrypoint
- [evaluate.py](/d:/model/evaluate.py): offline evaluation entrypoint

## Notes

- The current workspace does not yet have `torch/transformers/peft` installed, so the implementation was validated with static compilation rather than a real training run.
- The code assumes the local Qwen checkpoint exposes image tokens in `input_ids`. If a newer Transformers release changes that interface, update the image-token mask extraction in [dr_qwen/modeling.py](/d:/model/dr_qwen/modeling.py).
