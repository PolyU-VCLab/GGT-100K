#!/usr/bin/env python3
"""
LoRA finetune Qwen-Image-Edit-2511 for image restoration (LQ + prompt -> GT).

Pass --config path/to.yml (see train_lora_qwen2511_restoration.yml) or rely on TrainConfig defaults in code.
Requires diffusers with QwenImageEditPlusPipeline (see Qwen-Image-Edit-2511 README).
Training follows Flow-Matching objective from train_dreambooth_lora_qwen_image.py; conditioning matches
pipeline_qwenimage_edit_plus (concat packed noisy target latents + packed LQ latents).

Spatial layout is controlled by `spatial_alignment` (see TrainConfig):
  - official: same as upstream pipeline (384² text/condition image, 1024² VAE LQ+GT, ~1024² output area).
  - hybrid_512: 384² condition image for encode_prompt; VAE LQ/GT and denoise resolution use `image_size` (512 by default).
  - hybrid_512_random_crop: same VAE/cond sizes as hybrid_512; if both LQ and GT are at least vw×vh, take a shared
    random vw×vh crop (else unchanged, then preprocess resizes as usual).
Multi-GPU: use train_lora_qwen2511_restoration_multigpu.py with torchrun.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

import yaml

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model_state_dict
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import set_seed

from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
from diffusers.optimization import get_scheduler
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift, retrieve_timesteps
from diffusers.training_utils import (
    _collate_lora_metadata,
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
# ========================= TrainConfig (defaults; override via YAML) =========================
@dataclass
class TrainConfig:
    # Paths
    pretrained_model_path: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "Qwen-Image-Edit-2511"
    )
    data_jsonl: str = (
        "/home/notebook/data/group/zjx/project/RealLQ/baseline_training_data/training_pairs_syn_real.jsonl"
    )
    output_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora_out_2511_restoration")

    # Data / run
    max_train_steps: int = 2000
    train_batch_size: int = 1
    num_workers: int = 2
    seed: int = 42
    # Square side in pixels for VAE LQ/GT + output when spatial_alignment == hybrid_512 (snapped to VAE grid).
    image_size: int = 512
    # official: match upstream QwenImageEditPlusPipeline (384 cond, 1024 VAE, ~1024 output).
    # hybrid_512: 384 cond + 512 VAE/output (pipe() cannot do the latter; eval uses a local denoise path).
    # hybrid_512_random_crop: like hybrid_512, but random shared crop to vw×vh when both sides are large enough.
    spatial_alignment: str = "hybrid_512_random_crop"

    # Optim
    learning_rate: float = 1e-4
    lr_scheduler: str = "constant"
    lr_warmup_steps: int = 0
    adam_weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1

    # LoRA
    lora_rank: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_target_modules: Tuple[str, ...] = ("to_k", "to_q", "to_v", "to_out.0")

    # Diffusion / text
    weighting_scheme: str = "none"
    max_sequence_length: int = 512
    mixed_precision: str = "bf16"  # "no" | "fp16" | "bf16"

    # Checkpoint / eval
    save_every_steps: int = 500
    save_step_one: bool = True  # always save checkpoint-1 when first optimizer step completes
    first_step_eval_max_samples: int = 4  # run_eval subset after step 1 (0 to skip)
    eval_every_steps: int = 200
    eval_num_samples: int = 20
    eval_inference_steps: int = 40
    eval_true_args_scale: float = 4.0  # maps to QwenImageEditPlusPipeline true_cfg_scale
    eval_guidance_scale: float = 1.0
    # Optional extra eval split (multi-GPU: each rank runs a shard of indices). Empty/missing file skips.
    test_data_jsonl: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "testdata", "pairs.jsonl"
    )
    # None = run inference on all rows in test_data_jsonl; int caps count.
    eval_test_num_samples: Optional[int] = None

    gradient_checkpointing: bool = True
    local_files_only: bool = True


_PATH_KEYS = frozenset({"pretrained_model_path", "data_jsonl", "output_dir", "test_data_jsonl"})
_SPATIAL_ALIGNMENTS = frozenset({"official", "hybrid_512", "hybrid_512_random_crop"})
# Relative paths in YAML are resolved against this repo root, not /tmp when train.sh uses a temp config.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
# Minimal shard check: repo clone may ship configs/index only without weight files.
_PRETRAINED_MARKERS = (
    "text_encoder/model-00001-of-00004.safetensors",
    "transformer/diffusion_pytorch_model-00001-of-00005.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
)


def validate_pretrained_model_dir(model_dir: str) -> None:
    """Fail fast when Qwen-Image-Edit-2511 weights are missing (common with metadata-only checkouts)."""
    root = os.path.abspath(os.path.expanduser(model_dir))
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"pretrained_model_path is not a directory: {root}\n"
            "Download Qwen/Qwen-Image-Edit-2511 (Hugging Face / ModelScope) or pass --qwen-pretrained-model."
        )
    missing = [rel for rel in _PRETRAINED_MARKERS if not os.path.isfile(os.path.join(root, rel))]
    if missing:
        raise FileNotFoundError(
            "Incomplete Qwen-Image-Edit-2511 weights under:\n"
            f"  {root}\n"
            "Missing:\n"
            + "".join(f"  - {m}\n" for m in missing)
            + "The GGT-100K tree may only include config/index files. "
            "Place full weights here or set pretrained_model_path / --qwen-pretrained-model."
        )


def load_train_config(config_path: Optional[str]) -> TrainConfig:
    if not config_path:
        return TrainConfig()
    path = os.path.abspath(config_path)
    base_dir = os.path.dirname(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw = raw or {}
    field_names = {f.name for f in fields(TrainConfig)}
    kwargs: Dict[str, Any] = {}
    for key, val in raw.items():
        if key not in field_names:
            continue
        if key == "lora_target_modules" and isinstance(val, list):
            val = tuple(val)
        if key in _PATH_KEYS and isinstance(val, str) and val and not os.path.isabs(val):
            if key in ("pretrained_model_path", "test_data_jsonl"):
                val = os.path.normpath(os.path.join(_REPO_ROOT, val))
            else:
                val = os.path.normpath(os.path.join(base_dir, val))
        kwargs[key] = val
    cfg = replace(TrainConfig(), **kwargs)
    if cfg.spatial_alignment not in _SPATIAL_ALIGNMENTS:
        raise ValueError(
            f"spatial_alignment must be one of {sorted(_SPATIAL_ALIGNMENTS)}, got {cfg.spatial_alignment!r}"
        )
    validate_pretrained_model_dir(cfg.pretrained_model_path)
    return cfg


# =====================================================================

# Match pipeline_qwenimage_edit_plus (condition vs VAE branch target areas).
CONDITION_AREA = 384 * 384
OFFICIAL_VAE_AREA = 1024 * 1024


class SpatialPlan(NamedTuple):
    cond_w: int
    cond_h: int
    vae_lq_w: int
    vae_lq_h: int
    out_w: int
    out_h: int


def calculate_dimensions(target_area: float, aspect_ratio: float) -> Tuple[int, int]:
    """Width, height in pixels (multiple of 32), same convention as QwenImageEditPlusPipeline."""
    w = math.sqrt(target_area * aspect_ratio)
    h = w / aspect_ratio
    w = round(w / 32) * 32
    h = round(h / 32) * 32
    return int(w), int(h)


def load_pairs(jsonl_path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def fixed_square_spatial(side: int, vae_scale_factor: int) -> Tuple[int, int, int, int]:
    """Square (vae_w, vae_h, cond_w, cond_h) for fixed-resolution datasets; snapped to VAE packing grid."""
    m = vae_scale_factor * 2
    s = max(m, (side // m) * m)
    return s, s, s, s


def resolve_training_spatial(cfg: TrainConfig, vae_scale_factor: int) -> Tuple[int, int, int, int]:
    """Return (vae_w, vae_h, cond_w, cond_h) for the training forward.

    - official: same as upstream QwenImageEditPlus (384² condition image, 1024² VAE LQ/GT + denoise).
    - hybrid_512: 384² condition for encode_prompt; VAE LQ/GT and output at cfg.image_size (snapped to grid).
    - hybrid_512_random_crop: same (vw, vh, cw, ch) as hybrid_512; training loop applies a shared random crop when possible.
    """
    if cfg.spatial_alignment == "official":
        cw, ch = calculate_dimensions(float(CONDITION_AREA), 1.0)
        vw, vh = calculate_dimensions(float(OFFICIAL_VAE_AREA), 1.0)
        return vw, vh, cw, ch
    if cfg.spatial_alignment in ("hybrid_512", "hybrid_512_random_crop"):
        vw, vh, _, _ = fixed_square_spatial(cfg.image_size, vae_scale_factor)
        cw, ch = calculate_dimensions(float(CONDITION_AREA), 1.0)
        return vw, vh, cw, ch
    raise ValueError(f"Unknown spatial_alignment: {cfg.spatial_alignment!r}")


def aligned_random_square_crop_if_large(
    lq: Image.Image,
    gt: Image.Image,
    crop_w: int,
    crop_h: int,
) -> Tuple[Image.Image, Image.Image]:
    """If both images share the same size and are at least crop_w×crop_h, apply one random shared crop."""
    if lq.size != gt.size:
        return lq, gt
    w, h = gt.size
    if w < crop_w or h < crop_h:
        return lq, gt
    if w == crop_w and h == crop_h:
        return lq, gt
    left = random.randint(0, w - crop_w)
    top = random.randint(0, h - crop_h)
    box = (left, top, left + crop_w, top + crop_h)
    return lq.crop(box), gt.crop(box)


class RestorationJsonlDataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.rows = load_pairs(jsonl_path)
        if not self.rows:
            raise ValueError(f"No rows in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        return {"lq_path": r["lq"], "gt_path": r["gt"], "prompt": r["prompt"]}


def collate_batch(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "lq_path": [s["lq_path"] for s in samples],
        "gt_path": [s["gt_path"] for s in samples],
        "prompt": [s["prompt"] for s in samples],
    }


def retrieve_latents(encoder_output: torch.Tensor, generator: torch.Generator | None, sample: bool) -> torch.Tensor:
    if hasattr(encoder_output, "latent_dist"):
        return encoder_output.latent_dist.sample(generator) if sample else encoder_output.latent_dist.mode()
    if hasattr(encoder_output, "latents"):
        return encoder_output.latents
    raise AttributeError("Could not read latents from encoder output")


def encode_vae_normalized(
    vae: AutoencoderKLQwenImage,
    pixels_5d: torch.Tensor,
    latents_mean: torch.Tensor,
    inv_std: torch.Tensor,
    generator: torch.Generator | None,
    sample_latents: bool,
) -> torch.Tensor:
    """pixels_5d: (B,C,1,H,W) in VAE input value range from image_processor.preprocess."""
    enc = vae.encode(pixels_5d.to(dtype=vae.dtype))
    z = retrieve_latents(enc, generator, sample=sample_latents)
    mean = latents_mean.to(device=z.device, dtype=z.dtype)
    std = inv_std.to(device=z.device, dtype=z.dtype)
    return (z - mean) * std


def get_sigmas(
    timesteps: torch.Tensor,
    scheduler_copy: FlowMatchEulerDiscreteScheduler,
    n_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    sigmas = scheduler_copy.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = scheduler_copy.timesteps.to(device)
    timesteps = timesteps.to(device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def build_img_shapes(
    batch_size: int,
    height_px: int,
    width_px: int,
    vae_w: int,
    vae_h: int,
    vae_scale_factor: int,
) -> List[List[Tuple[int, int, int]]]:
    inner = [
        (1, height_px // vae_scale_factor // 2, width_px // vae_scale_factor // 2),
        (1, vae_h // vae_scale_factor // 2, vae_w // vae_scale_factor // 2),
    ]
    return [inner] * batch_size


def _ensure_prompt_mask(prompt_embeds: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """diffusers QwenImageEditPlusPipeline.encode_prompt sets mask to None when all positions are valid."""
    if mask is not None:
        return mask
    return torch.ones(
        prompt_embeds.shape[0],
        prompt_embeds.shape[1],
        device=prompt_embeds.device,
        dtype=torch.bool,
    )


@torch.no_grad()
def encode_prompt_batch(
    pipe: QwenImageEditPlusPipeline,
    prompts: List[str],
    condition_pils: List[Image.Image],
    device: torch.device,
    max_sequence_length: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # QwenImageEditPlusPipeline._get_qwen_prompt_embeds builds one prefix with ALL list images, then
    # prepends it to every prompt — so batch B yields B^2 <|image_pad|> tokens but only B images, and
    # the Qwen2-VL processor hits IndexError (e.g. index 16, size 16 when B=16). Encode per sample and stack.
    if len(prompts) != len(condition_pils):
        raise ValueError(
            f"prompts ({len(prompts)}) and condition_pils ({len(condition_pils)}) must have the same length"
        )
    if len(prompts) <= 1:
        pe, pm = pipe.encode_prompt(
            prompt=prompts,
            image=condition_pils,
            device=device,
            max_sequence_length=max_sequence_length,
        )
        return pe, _ensure_prompt_mask(pe, pm)
    pe_chunks: List[torch.Tensor] = []
    pm_chunks: List[torch.Tensor] = []
    for p, pil in zip(prompts, condition_pils):
        pe, pm = pipe.encode_prompt(
            prompt=[p],
            image=[pil],
            device=device,
            max_sequence_length=max_sequence_length,
        )
        pe_chunks.append(pe)
        pm_chunks.append(_ensure_prompt_mask(pe, pm))
    max_len = max(t.shape[1] for t in pe_chunks)
    padded_pe: List[torch.Tensor] = []
    padded_pm: List[torch.Tensor] = []
    for pe, pm in zip(pe_chunks, pm_chunks):
        pad = max_len - pe.shape[1]
        if pad:
            pe = F.pad(pe, (0, 0, 0, pad))
            pm = F.pad(pm, (0, pad))
        padded_pe.append(pe)
        padded_pm.append(pm)
    return torch.cat(padded_pe, dim=0), torch.cat(padded_pm, dim=0)


def _unwrap_transformer(transformer: torch.nn.Module) -> torch.nn.Module:
    return transformer.module if hasattr(transformer, "module") else transformer


def save_lora_checkpoint(transformer: torch.nn.Module, output_dir: str, step: int) -> None:
    raw = _unwrap_transformer(transformer)
    ckpt = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(ckpt, exist_ok=True)
    sd = get_peft_model_state_dict(raw)
    QwenImageEditPlusPipeline.save_lora_weights(
        ckpt,
        transformer_lora_layers=sd,
        **_collate_lora_metadata({"transformer": raw}),
    )


def parse_global_step_from_checkpoint_dir(checkpoint_dir: str) -> int:
    base = os.path.basename(os.path.normpath(checkpoint_dir))
    if not base.startswith("checkpoint-"):
        raise ValueError(
            f"Cannot infer global step from directory name {base!r}; "
            "expected a folder named like checkpoint-4500."
        )
    suffix = base[len("checkpoint-") :]
    try:
        return int(suffix)
    except ValueError as e:
        raise ValueError(
            f"Invalid checkpoint folder name {base!r}; expected checkpoint-<integer>."
        ) from e


def persist_experiment_config(
    cfg: TrainConfig,
    output_dir: str,
    config_path: Optional[str],
    rank: int,
) -> None:
    if rank != 0:
        return
    os.makedirs(output_dir, exist_ok=True)
    if config_path and os.path.isfile(config_path):
        base = os.path.basename(config_path)
        shutil.copy2(config_path, os.path.join(output_dir, base or "train_config_source.yml"))
    d = asdict(cfg)
    if isinstance(d.get("lora_target_modules"), tuple):
        d["lora_target_modules"] = list(d["lora_target_modules"])
    with open(os.path.join(output_dir, "resolved_train_config.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)


def run_eval(
    pipe: QwenImageEditPlusPipeline,
    eval_rows: List[Dict[str, str]],
    out_dir: str,
    global_step: int,
    args: TrainConfig,
    device: torch.device,
    weight_dtype: torch.dtype,
    max_samples: Optional[int] = None,
    eval_rel_subpath: Optional[str] = None,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    rows = eval_rows if max_samples is None else eval_rows[:max_samples]
    if not rows:
        return
    step_dir = os.path.join(out_dir, f"eval_step_{global_step:06d}")
    sub = os.path.join(step_dir, eval_rel_subpath) if eval_rel_subpath else step_dir
    os.makedirs(sub, exist_ok=True)
    pipe.set_progress_bar_config(disable=True)
    wrapped_tf = pipe.transformer
    raw_tf = _unwrap_transformer(wrapped_tf)
    was_training = raw_tf.training
    # Pipeline __call__ uses self.transformer.config; DDP has no .config — use bare module for eval.
    pipe.transformer = raw_tf
    try:
        raw_tf.eval()
        neg = " "
        # Match standalone scripts (e.g. 4kSR.py): raw PIL, no height/width. The pipeline derives output
        # size and VAE conditioning sizes together from the image aspect ratio and its internal 1024²
        # VAE branch. Pre-resizing to train `image_size` and forcing height/width broke img_shapes: noisy
        # latents were 512 while cond latents still used ~1024 packing, inconsistent with the model.
        _lan = getattr(Image, "Resampling", Image).LANCZOS
        for i, row in enumerate(rows):
            if world_size > 1 and (i % world_size) != rank:
                continue
            lq = Image.open(row["lq"]).convert("RGB")
            gt = Image.open(row["gt"]).convert("RGB")
            prompt = row["prompt"]
            gen = torch.Generator(device=device).manual_seed(int(args.seed) + i)
            inputs = {
                "image": lq,
                "prompt": prompt,
                "generator": gen,
                "true_cfg_scale": args.eval_true_args_scale,
                "negative_prompt": neg,
                "num_inference_steps": args.eval_inference_steps,
                "max_sequence_length": args.max_sequence_length,
            }
            if getattr(pipe.transformer.config, "guidance_embeds", False) and args.eval_guidance_scale is not None:
                inputs["guidance_scale"] = args.eval_guidance_scale
            with torch.inference_mode():
                if weight_dtype == torch.bfloat16 or weight_dtype == torch.float16:
                    with torch.autocast(device_type=device.type, dtype=weight_dtype):
                        out = pipe(**inputs)
                else:
                    out = pipe(**inputs)
            pred = out.images[0]
            pred.save(os.path.join(sub, f"{i:02d}_pred.png"))
            pw, ph = pred.size
            gt.resize((pw, ph), _lan).save(os.path.join(sub, f"{i:02d}_gt.png"))
            lq.resize((pw, ph), _lan).save(os.path.join(sub, f"{i:02d}_lq.png"))
    finally:
        pipe.transformer = wrapped_tf
        if was_training:
            raw_tf.train()
        pipe.set_progress_bar_config(disable=None)


def train(
    args: TrainConfig,
    config_path: Optional[str] = None,
    distributed: bool = False,
    local_rank: int = 0,
    rank: int = 0,
    world_size: int = 1,
    resume_from_checkpoint: Optional[str] = None,
    resume_weight_name: str = "pytorch_lora_weights.safetensors",
) -> None:
    is_dist = distributed and world_size > 1
    set_seed(args.seed + rank if is_dist else args.seed)
    if is_dist:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for practical training with this stack.")

    os.makedirs(args.output_dir, exist_ok=True)
    persist_experiment_config(args, args.output_dir, config_path, rank)

    weight_dtype = torch.float32
    if args.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    pipe = QwenImageEditPlusPipeline.from_pretrained(
        args.pretrained_model_path,
        torch_dtype=weight_dtype,
        local_files_only=args.local_files_only,
    )
    pipe.to(device)

    vae = pipe.vae
    transformer = pipe.transformer
    text_encoder = pipe.text_encoder
    noise_scheduler = pipe.scheduler

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer.requires_grad_(False)

    vae_scale_factor = 2 ** len(vae.temperal_downsample)
    latents_mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(device)
    inv_std = (1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1)).to(device)

    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=list(args.lora_target_modules),
    )
    transformer.add_adapter(lora_config)

    resume_initial_step = 0
    if resume_from_checkpoint:
        ckpt_dir = os.path.abspath(os.path.expanduser(resume_from_checkpoint))
        if not os.path.isdir(ckpt_dir):
            raise FileNotFoundError(f"resume_from_checkpoint is not a directory: {ckpt_dir}")
        weight_path = os.path.join(ckpt_dir, resume_weight_name)
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(f"Missing LoRA weights in checkpoint: {weight_path}")
        resume_initial_step = parse_global_step_from_checkpoint_dir(ckpt_dir)
        pipe.load_lora_weights(
            ckpt_dir,
            weight_name=resume_weight_name,
            adapter_name="default",
            hotswap=True,
            local_files_only=args.local_files_only,
        )
        if rank == 0:
            print(
                f"Resumed LoRA from {ckpt_dir} (global_step={resume_initial_step}). "
                "Optimizer/scheduler state was not saved; LoRA weights and LR schedule are aligned to step."
            )
        if is_dist:
            dist.barrier()

    if is_dist:
        transformer = DDP(
            transformer,
            device_ids=[local_rank],
            output_device=local_rank,
            gradient_as_bucket_view=True,
        )
        pipe.transformer = transformer

    if args.mixed_precision == "fp16":
        cast_training_params([_unwrap_transformer(transformer)], dtype=torch.float32)

    trainable = [p for p in _unwrap_transformer(transformer).parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.adam_weight_decay)

    dataset = RestorationJsonlDataset(args.data_jsonl)
    sampler: Optional[DistributedSampler] = None
    if is_dist:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed,
        )
        shuffle = False
    else:
        shuffle = True
    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=shuffle,
        sampler=sampler,
        drop_last=is_dist,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
        pin_memory=True,
    )

    max_steps = args.max_train_steps
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=max_steps * args.gradient_accumulation_steps,
    )
    if resume_initial_step > 0:
        for _ in range(resume_initial_step):
            lr_scheduler.step()

    eval_rows = load_pairs(args.data_jsonl)[: args.eval_num_samples]

    test_eval_rows: List[Dict[str, str]] = []
    test_jsonl = (args.test_data_jsonl or "").strip()
    if test_jsonl and os.path.isfile(test_jsonl):
        test_eval_rows = load_pairs(test_jsonl)
        if args.eval_test_num_samples is not None:
            test_eval_rows = test_eval_rows[: args.eval_test_num_samples]
    global_step = resume_initial_step
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)
    pbar = (
        tqdm(total=max_steps, initial=resume_initial_step, desc="train") if rank == 0 else None
    )
    accum = args.gradient_accumulation_steps

    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    data_iter = iter(loader)
    while global_step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            data_iter = iter(loader)
            batch = next(data_iter)

        bs = len(batch["prompt"])
        if bs != args.train_batch_size:
            continue

        vw, vh, cw, ch = resolve_training_spatial(args, vae_scale_factor)
        height_px, width_px = vh, vw
        vw0, vh0 = vw, vh
        use_train_random_crop = args.spatial_alignment == "hybrid_512_random_crop"

        gt_tensors: List[torch.Tensor] = []
        lq_tensors: List[torch.Tensor] = []
        cond_pils: List[Image.Image] = []

        for bi in range(bs):
            lq = Image.open(batch["lq_path"][bi]).convert("RGB")
            gt = Image.open(batch["gt_path"][bi]).convert("RGB")
            if use_train_random_crop:
                lq, gt = aligned_random_square_crop_if_large(lq, gt, vw, vh)
            cond_pils.append(pipe.image_processor.resize(lq, ch, cw))
            gt_tensors.append(pipe.image_processor.preprocess(gt, vh, vw).unsqueeze(2))
            lq_tensors.append(pipe.image_processor.preprocess(lq, vh, vw).unsqueeze(2))

        gen = torch.Generator(device=device).manual_seed(random.randint(0, 2**31 - 1))

        with torch.no_grad():
            pe, pm = encode_prompt_batch(
                pipe, batch["prompt"], cond_pils, device, args.max_sequence_length
            )

        gt_5d = torch.cat(gt_tensors, dim=0).to(device=device, dtype=vae.dtype)
        lq_5d = torch.cat(lq_tensors, dim=0).to(device=device, dtype=vae.dtype)

        with torch.no_grad():
            tgt_z = encode_vae_normalized(vae, gt_5d, latents_mean, inv_std, gen, sample_latents=True)
            cond_z = encode_vae_normalized(vae, lq_5d, latents_mean, inv_std, gen, sample_latents=False)

        z_dim = tgt_z.shape[1]
        lz, lw = tgt_z.shape[3], tgt_z.shape[4]

        noise = torch.randn_like(tgt_z)
        u = compute_density_for_timestep_sampling(
            weighting_scheme=args.weighting_scheme,
            batch_size=bs,
            device=device,
            generator=gen,
        )
        indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
        # Scheduler timesteps live on CPU; indices from sampling are on `device`.
        timesteps = noise_scheduler_copy.timesteps[indices.cpu()].to(device=device, dtype=torch.float32)

        sigmas = get_sigmas(timesteps, noise_scheduler_copy, n_dim=tgt_z.ndim, dtype=tgt_z.dtype, device=device)
        noisy_z = (1.0 - sigmas) * tgt_z + sigmas * noise

        packed_tgt = QwenImageEditPlusPipeline._pack_latents(
            noisy_z.permute(0, 2, 1, 3, 4),
            bs,
            z_dim,
            lz,
            lw,
        )
        packed_cond = QwenImageEditPlusPipeline._pack_latents(
            cond_z.permute(0, 2, 1, 3, 4),
            bs,
            z_dim,
            cond_z.shape[3],
            cond_z.shape[4],
        )
        hidden = torch.cat([packed_tgt, packed_cond], dim=1)
        img_shapes = build_img_shapes(bs, height_px, width_px, vw0, vh0, vae_scale_factor)
        txt_lens = pm.sum(dim=1).tolist()

        target_vec = noise - tgt_z
        weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)

        transformer.train()
        if args.mixed_precision in ("fp16", "bf16") and device.type == "cuda":
            autocast_dtype = torch.float16 if args.mixed_precision == "fp16" else torch.bfloat16
            with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                with _unwrap_transformer(transformer).cache_context("cond"):
                    pred = transformer(
                        hidden_states=hidden,
                        timestep=timesteps / 1000,
                        guidance=None,
                        encoder_hidden_states_mask=pm,
                        encoder_hidden_states=pe,
                        img_shapes=img_shapes,
                        txt_seq_lens=txt_lens,
                        attention_kwargs=None,
                        return_dict=False,
                    )[0]
                pred = pred[:, : packed_tgt.size(1)]
                pred = QwenImageEditPlusPipeline._unpack_latents(pred, height_px, width_px, vae_scale_factor)
        else:
            with _unwrap_transformer(transformer).cache_context("cond"):
                pred = transformer(
                    hidden_states=hidden,
                    timestep=timesteps / 1000,
                    guidance=None,
                    encoder_hidden_states_mask=pm,
                    encoder_hidden_states=pe,
                    img_shapes=img_shapes,
                    txt_seq_lens=txt_lens,
                    attention_kwargs=None,
                    return_dict=False,
                )[0]
            pred = pred[:, : packed_tgt.size(1)]
            pred = QwenImageEditPlusPipeline._unpack_latents(pred, height_px, width_px, vae_scale_factor)

        loss = torch.mean(
            (weighting.float() * (pred.float() - target_vec.float()) ** 2).reshape(bs, -1),
            dim=1,
        ).mean()

        loss = loss / accum
        loss.backward()
        micro_step += 1

        if micro_step % accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(loss=float(loss.detach() * accum), lr=lr_scheduler.get_last_lr()[0])

            save_ckpt = False
            if args.save_step_one and global_step == 1:
                save_ckpt = True
            elif args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                save_ckpt = True
            if save_ckpt and rank == 0:
                save_lora_checkpoint(transformer, args.output_dir, global_step)
            if is_dist and save_ckpt:
                dist.barrier()

            if global_step == 1 and args.first_step_eval_max_samples > 0:
                ws = world_size if is_dist else 1
                r = rank if is_dist else 0
                run_eval(
                    pipe,
                    eval_rows,
                    args.output_dir,
                    global_step,
                    args,
                    device,
                    weight_dtype,
                    max_samples=args.first_step_eval_max_samples,
                    rank=r,
                    world_size=ws,
                )
                if test_eval_rows:
                    run_eval(
                        pipe,
                        test_eval_rows,
                        args.output_dir,
                        global_step,
                        args,
                        device,
                        weight_dtype,
                        eval_rel_subpath="testdata",
                        rank=r,
                        world_size=ws,
                    )
            if is_dist and global_step == 1 and args.first_step_eval_max_samples > 0:
                dist.barrier()

            if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                ws = world_size if is_dist else 1
                r = rank if is_dist else 0
                skip_dup = global_step == 1 and args.first_step_eval_max_samples > 0
                if not skip_dup:
                    run_eval(
                        pipe,
                        eval_rows,
                        args.output_dir,
                        global_step,
                        args,
                        device,
                        weight_dtype,
                        rank=r,
                        world_size=ws,
                    )
                    if test_eval_rows:
                        run_eval(
                            pipe,
                            test_eval_rows,
                            args.output_dir,
                            global_step,
                            args,
                            device,
                            weight_dtype,
                            eval_rel_subpath="testdata",
                            rank=r,
                            world_size=ws,
                        )
            if is_dist and args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                dist.barrier()

            if global_step >= max_steps:
                break

    if pbar is not None:
        pbar.close()

    if rank == 0:
        final_dir = os.path.join(args.output_dir, "final")
        os.makedirs(final_dir, exist_ok=True)
        QwenImageEditPlusPipeline.save_lora_weights(
            final_dir,
            transformer_lora_layers=get_peft_model_state_dict(_unwrap_transformer(transformer)),
            **_collate_lora_metadata({"transformer": _unwrap_transformer(transformer)}),
        )
        print("Saved LoRA to", os.path.abspath(final_dir))
    if is_dist:
        dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA finetune Qwen-Image-Edit-2511 for restoration.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML config file (paths in YAML may be relative to the config file directory).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Directory saved as checkpoint-<step> (e.g. .../checkpoint-4500). Loads LoRA weights and continues "
        "from that step; optimizer state is re-initialized.",
    )
    parser.add_argument(
        "--resume-weight-name",
        type=str,
        default="pytorch_lora_weights.safetensors",
        help="LoRA weights filename inside the checkpoint directory.",
    )
    cli = parser.parse_args()
    train(
        load_train_config(cli.config),
        config_path=cli.config,
        resume_from_checkpoint=cli.resume_from_checkpoint,
        resume_weight_name=cli.resume_weight_name,
    )
