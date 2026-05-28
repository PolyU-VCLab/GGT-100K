#!/usr/bin/env python3
"""
Multi-GPU (DDP) LoRA training for Qwen-Image-Edit-2511 restoration.

Launch (example, 4 GPUs):
  torchrun --standalone --nproc_per_node=4 train_lora_qwen2511_restoration_multigpu.py \\
      --config train_lora_qwen2511_restoration.yml

`train_batch_size` in the YAML is per GPU; effective batch = train_batch_size * num_gpus * gradient_accumulation_steps.

Eval splits training JSONL (`eval_num_samples`) and optional `test_data_jsonl` under `eval_step_*/testdata/`; inference is sharded by sample index across ranks.

Spatial layout (same as single-GPU script, set in YAML `spatial_alignment`):
  - official: 384² condition image + 1024² VAE LQ/GT (matches upstream / default eval sizing).
  - hybrid_512: 384² condition for text encoding only; VAE and denoise at `image_size` (e.g. 512).
  - hybrid_512_random_crop: same as hybrid_512; when LQ/GT are at least that size (paired, same dimensions),
    apply one shared random square crop to `image_size` before VAE preprocess (smaller images stay resize-only).
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from train_lora_qwen2511_restoration import load_train_config, train


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="DDP LoRA training (Qwen-Image-Edit-2511 restoration).")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML config file (paths may be relative to the config directory).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="checkpoint-<step> directory to load LoRA from and continue training (optimizer not restored).",
    )
    parser.add_argument(
        "--resume-weight-name",
        type=str,
        default="pytorch_lora_weights.safetensors",
        help="LoRA weights filename inside the checkpoint directory.",
    )
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    try:
        cfg = load_train_config(args.config)
        train(
            cfg,
            config_path=args.config,
            distributed=True,
            local_rank=local_rank,
            rank=rank,
            world_size=world_size,
            resume_from_checkpoint=args.resume_from_checkpoint,
            resume_weight_name=args.resume_weight_name,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
