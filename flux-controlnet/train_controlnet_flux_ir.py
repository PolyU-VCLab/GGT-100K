#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import copy
import gc
import json
import logging
import math
import os
import random
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path


from ram_bootstrap import ensure_ram_on_path
from flux_env import ensure_bitsandbytes_safe_for_diffusers

ensure_ram_on_path()

import accelerate
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate import DistributedDataParallelKwargs, InitProcessGroupKwargs
from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
from datasets import Dataset, Features, Value, concatenate_datasets, load_dataset
from huggingface_hub import create_repo, upload_folder
from packaging import version
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    CLIPTextModel,
    T5EncoderModel,
)

import diffusers

_BITSANDBYTES_OK = ensure_bitsandbytes_safe_for_diffusers()

from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxTransformer2DModel,
)
from diffusers.models.controlnets.controlnet_flux import FluxControlNetModel
from diffusers.optimization import get_scheduler
from diffusers.pipelines.flux.pipeline_flux_controlnet import FluxControlNetPipeline
from diffusers.training_utils import compute_density_for_timestep_sampling, free_memory
from diffusers.utils import check_min_version, is_wandb_available, load_image, make_image_grid
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_torch_npu_available, is_xformers_available
from diffusers.utils.torch_utils import is_compiled_module


if is_wandb_available():
    import wandb

check_min_version("0.34.0.dev0")

logger = get_logger(__name__)
if is_torch_npu_available():
    torch.npu.config.allow_internal_format = False

# ---------------------------------------------------------------------------
# IR (Image Restoration) defaults
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_DATA_ALIASES = {}

# Validation JSONL and RAM/FLUX checkpoints are passed via CLI (train.sh resolves cluster defaults).
DEFAULT_VALIDATION_JSONL = None
DEFAULT_RAM_PATH = None
DEFAULT_PRETRAINED_MODEL = "/home/notebook/data/group/zzq/LowLevelLLM/models/diffusion_models/FLUX.1-dev"


def resize_short_side(image: Image.Image, size: int) -> Image.Image:
    """Resize so that the short side equals *size*, preserving aspect ratio."""
    w, h = image.size
    if min(w, h) >= size:
        return image
    if w < h:
        new_w, new_h = size, int(h * size / w)
    else:
        new_h, new_w = size, int(w * size / h)
    return image.resize((new_w, new_h), Image.LANCZOS)


def paired_random_crop(img_a: Image.Image, img_b: Image.Image, size: int) -> tuple:
    """Random-crop two images at the same spatial location.
    Both images must already have the same dimensions and short side >= *size*.
    """
    w, h = img_a.size
    left = random.randint(0, max(w - size, 0))
    top = random.randint(0, max(h - size, 0))
    box = (left, top, left + size, top + size)
    return img_a.crop(box), img_b.crop(box)


def resize_short_side_then_center_crop(image: Image.Image, size: int) -> Image.Image:
    """Used only for validation (deterministic crop)."""
    w, h = image.size
    if w < h:
        new_w, new_h = size, int(h * size / w)
    else:
        new_h, new_w = size, int(w * size / h)
    image = image.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return image.crop((left, top, left + size, top + size))


def save_validation_images_to_disk(image_logs, args, step, is_final_validation):
    tag = "final" if is_final_validation else f"step_{step}"
    base = Path(args.validation_save_dir) if args.validation_save_dir else Path(args.output_dir) / "validations"
    out_dir = base / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, log in enumerate(image_logs):
        cond = log["validation_image"]
        samples = log["images"]
        prompt_text = log.get("validation_prompt", "")
        deg_type = log.get("degradation_type", "")
        prefix = f"{idx:03d}_{deg_type}" if deg_type else f"{idx:03d}"
        cond.save(out_dir / f"{prefix}_cond.png")
        for j, img in enumerate(samples):
            img.save(out_dir / f"{prefix}_sample_{j:02d}.png")
        with open(out_dir / f"{prefix}_prompt.txt", "w") as f:
            f.write(prompt_text)
    logger.info(f"Validation images saved to {out_dir}")


def load_validation_samples(jsonl_path: str, samples_per_type: int = 1) -> list:
    """Load val JSONL and pick up to ``samples_per_type`` images per degradation type."""
    import json
    from collections import OrderedDict

    type_to_samples = OrderedDict()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            deg_type = item.get("type", "unknown")
            if deg_type not in type_to_samples:
                type_to_samples[deg_type] = []
            if len(type_to_samples[deg_type]) < samples_per_type:
                type_to_samples[deg_type].append(item)

    samples = []
    for deg_type, items in type_to_samples.items():
        samples.extend(items)

    summary = {deg_type: len(items) for deg_type, items in type_to_samples.items()}
    logger.info(f"Validation: loaded {len(samples)} samples from {jsonl_path} with per-type counts: {summary}")
    return samples


def log_validation(
    vae, flux_transformer, flux_controlnet, args, accelerator, weight_dtype, step,
    validation_samples=None,
    ram_model=None, ram_transforms_fn=None, is_final_validation=False,
):
    logger.info("Running validation... ")

    if not is_final_validation:
        flux_controlnet = accelerator.unwrap_model(flux_controlnet)
        pipeline = FluxControlNetPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            controlnet=flux_controlnet,
            transformer=flux_transformer,
            torch_dtype=torch.bfloat16,
        )
    else:
        flux_controlnet = FluxControlNetModel.from_pretrained(
            args.output_dir, torch_dtype=torch.bfloat16, variant=args.save_weight_dtype
        )
        pipeline = FluxControlNetPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            controlnet=flux_controlnet,
            transformer=flux_transformer,
            torch_dtype=torch.bfloat16,
        )

    pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    if args.enable_xformers_memory_efficient_attention:
        pipeline.enable_xformers_memory_efficient_attention()

    if args.seed is None:
        generator = None
    else:
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)

    if validation_samples is None:
        validation_samples = []

    image_logs = []
    if is_final_validation or torch.backends.mps.is_available():
        autocast_ctx = nullcontext()
    else:
        autocast_ctx = torch.autocast(accelerator.device.type)

    from ram import inference_ram
    to_tensor = transforms.ToTensor()

    for sample in validation_samples:
        lq_path = sample["lq"]
        deg_type = sample.get("type", "unknown")

        validation_image = load_image(lq_path)
        validation_image = resize_short_side_then_center_crop(validation_image, args.resolution)

        with torch.no_grad():
            img_tensor = to_tensor(validation_image).unsqueeze(0)
            img_ram = ram_transforms_fn(img_tensor).to(accelerator.device, dtype=torch.float16)
            tags = inference_ram(img_ram, ram_model)
            validation_prompt = tags[0] if isinstance(tags, list) else tags

        prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(
            validation_prompt, prompt_2=validation_prompt
        )

        images = []
        for _ in range(args.num_validation_images):
            with autocast_ctx:
                image = pipeline(
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    control_image=validation_image,
                    num_inference_steps=28,
                    controlnet_conditioning_scale=1,
                    guidance_scale=3.5,
                    generator=generator,
                ).images[0]
            image = image.resize((args.resolution, args.resolution))
            images.append(image)
        image_logs.append({
            "validation_image": validation_image,
            "images": images,
            "validation_prompt": validation_prompt,
            "degradation_type": deg_type,
        })

    if accelerator.is_main_process and not args.no_save_validation_images:
        save_validation_images_to_disk(image_logs, args, step, is_final_validation)

    tracker_key = "test" if is_final_validation else "validation"
    for tracker in accelerator.trackers:
        if tracker.name == "tensorboard":
            for log in image_logs:
                images = log["images"]
                validation_prompt = log["validation_prompt"]
                validation_image = log["validation_image"]
                formatted_images = [np.asarray(validation_image)]
                for image in images:
                    formatted_images.append(np.asarray(image))
                formatted_images = np.stack(formatted_images)
                tracker.writer.add_images(validation_prompt, formatted_images, step, dataformats="NHWC")
        elif tracker.name == "wandb":
            formatted_images = []
            for log in image_logs:
                images = log["images"]
                validation_prompt = log["validation_prompt"]
                validation_image = log["validation_image"]
                deg_type = log.get("degradation_type", "")
                formatted_images.append(wandb.Image(validation_image, caption=f"LQ [{deg_type}]"))
                for image in images:
                    image = wandb.Image(image, caption=validation_prompt)
                    formatted_images.append(image)
            tracker.log({tracker_key: formatted_images})
        else:
            logger.warning(f"image logging not implemented for {tracker.name}")

    del pipeline
    free_memory()
    return image_logs


def save_model_card(repo_id: str, image_logs=None, base_model=str, repo_folder=None):
    img_str = ""
    if image_logs is not None:
        img_str = "You can find some example images below.\n\n"
        for i, log in enumerate(image_logs):
            images = log["images"]
            validation_prompt = log["validation_prompt"]
            validation_image = log["validation_image"]
            validation_image.save(os.path.join(repo_folder, "image_control.png"))
            img_str += f"prompt: {validation_prompt}\n"
            images = [validation_image] + images
            make_image_grid(images, 1, len(images)).save(os.path.join(repo_folder, f"images_{i}.png"))
            img_str += f"![images_{i})](./images_{i}.png)\n"

    model_description = f"""
# controlnet-{repo_id}

These are controlnet weights trained on {base_model} for image restoration.
{img_str}

## License

Please adhere to the licensing terms as described [here](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md)
"""

    model_card = load_or_create_model_card(
        repo_id_or_path=repo_id,
        from_training=True,
        license="other",
        base_model=base_model,
        model_description=model_description,
        inference=True,
    )

    tags = [
        "flux",
        "flux-diffusers",
        "image-restoration",
        "diffusers",
        "controlnet",
        "diffusers-training",
    ]
    model_card = populate_model_card(model_card, tags=tags)
    model_card.save(os.path.join(repo_folder, "README.md"))


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Flux ControlNet training script for Image Restoration (IR).")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=DEFAULT_PRETRAINED_MODEL,
        required=False,
        help="Path to pretrained FLUX.1-dev model directory.",
    )
    parser.add_argument(
        "--pretrained_vae_model_name_or_path", type=str, default=None,
        help="Path to an improved VAE.",
    )
    parser.add_argument(
        "--controlnet_model_name_or_path", type=str, default=None,
        help="Path to pretrained controlnet. If not specified, weights are initialized from transformer.",
    )
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--tokenizer_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="controlnet-flux-ir")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--crops_coords_top_left_h", type=int, default=0)
    parser.add_argument("--crops_coords_top_left_w", type=int, default=0)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=200001)
    parser.add_argument("--checkpointing_steps", type=int, default=10000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--scale_lr", action="store_true", default=False)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)
    parser.add_argument("--use_8bit_adam", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_adafactor", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-08)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_token", type=str, default=None)
    parser.add_argument("--hub_model_id", type=str, default=None)
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--report_to", type=str, default="tensorboard")
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    parser.add_argument("--enable_npu_flash_attention", action="store_true")
    parser.add_argument("--set_grads_to_none", action="store_true")

    # Data
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_config_name", type=str, default=None)
    parser.add_argument(
        "--train_data", type=str, nargs="+", default=None,
        help=f"Aliases or paths for training data. Built-in aliases: {list(TRAIN_DATA_ALIASES.keys())}. "
             "Example: --train_data syn sreal0425 (mix); --train_data sreal0425 (new real set only).",
    )
    parser.add_argument("--image_column", type=str, default="gt")
    parser.add_argument("--conditioning_image_column", type=str, default="lq")
    parser.add_argument("--caption_column", type=str, default="prompt")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--proportion_empty_prompts", type=float, default=0)

    # Validation
    parser.add_argument(
        "--validation_jsonl",
        type=str,
        default=DEFAULT_VALIDATION_JSONL,
        help=(
            "JSONL file for validation. Up to --validation_samples_per_type images are selected per degradation type. "
            "Set to empty string to disable validation."
        ),
    )
    parser.add_argument("--num_validation_images", type=int, default=2)
    parser.add_argument("--validation_samples_per_type", type=int, default=1)
    parser.add_argument("--validation_steps", type=int, default=10000)
    parser.add_argument("--validation_save_dir", type=str, default=None)
    parser.add_argument("--no_save_validation_images", action="store_true")
    parser.add_argument("--tracker_project_name", type=str, default="train_controlnet_flux_ir")

    # Flux-specific
    parser.add_argument("--num_double_layers", type=int, default=4)
    parser.add_argument("--num_single_layers", type=int, default=0)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--save_weight_dtype", type=str, default="fp32", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--weighting_scheme", type=str, default="logit_normal",
                        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"])
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)
    parser.add_argument("--enable_model_cpu_offload", action="store_true")
    parser.add_argument(
        "--image_interpolation_mode", type=str, default="lanczos",
        choices=[f.lower() for f in dir(transforms.InterpolationMode) if not f.startswith("__") and not f.endswith("__")],
    )

    # RAM
    parser.add_argument("--ram_path", type=str, default=DEFAULT_RAM_PATH,
                        help="Path to RAM model weights for auto-tagging GT images.")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    # Allow disabling validation by passing --validation_jsonl "".
    if args.validation_jsonl == "":
        args.validation_jsonl = None

    if args.dataset_name is None and args.train_data is None:
        args.train_data = ["syn"]

    if args.dataset_name is not None and args.train_data is not None:
        raise ValueError("Specify only one of `--dataset_name` or `--train_data`")

    if args.train_data is not None:
        resolved_paths = []
        data_tags = []
        for token in args.train_data:
            if token in TRAIN_DATA_ALIASES:
                resolved_paths.append(TRAIN_DATA_ALIASES[token])
                data_tags.append(token)
            else:
                resolved_paths.append(token)
                data_tags.append(Path(token).stem)
        args.jsonl_for_train = resolved_paths
        args.data_tag = "+".join(data_tags)
    else:
        args.jsonl_for_train = None
        args.data_tag = ""

    if args.proportion_empty_prompts < 0 or args.proportion_empty_prompts > 1:
        raise ValueError("`--proportion_empty_prompts` must be in the range [0, 1].")

    if args.validation_samples_per_type < 1:
        raise ValueError("`--validation_samples_per_type` must be >= 1.")

    if args.resolution % 8 != 0:
        raise ValueError("`--resolution` must be divisible by 8.")

    return args


def get_train_dataset(args, accelerator):
    def _iter_local_jsonl_rows(jsonl_path, required_columns):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {jsonl_path} at line {line_no}: {exc}") from exc

                missing = [col for col in required_columns if col not in record]
                if missing:
                    raise ValueError(
                        f"Missing required columns {missing} in {jsonl_path} at line {line_no}. "
                        f"Available columns: {sorted(record.keys())}"
                    )

                yield {col: record[col] for col in required_columns}

    with accelerator.main_process_first():
        if args.dataset_name is not None:
            dataset = load_dataset(args.dataset_name, args.dataset_config_name, cache_dir=args.cache_dir)
            train_ds = dataset["train"]
        elif args.jsonl_for_train is not None:
            keep_columns = list(dict.fromkeys([args.image_column, args.conditioning_image_column]))
            features = Features({col: Value("string") for col in keep_columns})
            parts = []
            for jsonl_path in args.jsonl_for_train:
                ds = Dataset.from_generator(
                    _iter_local_jsonl_rows,
                    features=features,
                    cache_dir=args.cache_dir,
                    gen_kwargs={"jsonl_path": jsonl_path, "required_columns": keep_columns},
                )
                parts.append(ds.flatten_indices())
                logger.info(f"Loaded {len(parts[-1])} examples from {jsonl_path}")
            train_ds = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
        else:
            raise ValueError("Specify `--dataset_name` or `--jsonl_for_train`")

        column_names = train_ds.column_names
        required = [args.image_column, args.conditioning_image_column]
        for col in required:
            if col not in column_names:
                raise ValueError(f"Column '{col}' not in dataset columns: {column_names}")

        train_ds = train_ds.shuffle(seed=args.seed)
        if args.max_train_samples is not None:
            train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))

    return train_ds


def prepare_train_dataset(dataset, accelerator, args):
    to_tensor_and_norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    def _open_image(val):
        if isinstance(val, Image.Image):
            return val.convert("RGB")
        return Image.open(val).convert("RGB")

    def preprocess_train(examples):
        gt_imgs = [_open_image(v) for v in examples[args.image_column]]
        lq_imgs = [_open_image(v) for v in examples[args.conditioning_image_column]]

        pixel_values = []
        cond_pixel_values = []
        for gt, lq in zip(gt_imgs, lq_imgs):
            gt = resize_short_side(gt, args.resolution)
            lq = lq.resize(gt.size, Image.LANCZOS)
            gt, lq = paired_random_crop(gt, lq, args.resolution)
            pixel_values.append(to_tensor_and_norm(gt))
            cond_pixel_values.append(to_tensor_and_norm(lq))

        examples["pixel_values"] = pixel_values
        examples["conditioning_pixel_values"] = cond_pixel_values
        return examples

    with accelerator.main_process_first():
        dataset = dataset.with_transform(preprocess_train)
    return dataset


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

    conditioning_pixel_values = torch.stack([example["conditioning_pixel_values"] for example in examples])
    conditioning_pixel_values = conditioning_pixel_values.to(memory_format=torch.contiguous_format).float()

    return {
        "pixel_values": pixel_values,
        "conditioning_pixel_values": conditioning_pixel_values,
    }


def main(args):
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
        )

    num_processes = int(os.environ.get("WORLD_SIZE", 1))
    effective_bs = args.train_batch_size * args.gradient_accumulation_steps * num_processes
    data_suffix = f"_data-{args.data_tag}" if args.data_tag else ""
    args.output_dir = f"{args.output_dir}{data_suffix}_bs{effective_bs}_lr{args.learning_rate}_{args.lr_scheduler}"

    logging_out_dir = Path(args.output_dir, args.logging_dir)

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        raise ValueError("Mixed precision training with bfloat16 is not supported on MPS.")

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(logging_out_dir))

    import datetime
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    init_kwargs = InitProcessGroupKwargs(timeout=datetime.timedelta(minutes=60))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[ddp_kwargs, init_kwargs],
    )

    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name, exist_ok=True, token=args.hub_token
            ).repo_id

    if args.validation_save_dir is None:
        args.validation_save_dir = str(Path(args.output_dir) / "validations")

    # Load tokenizers and text encoders
    tokenizer_one = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision,
    )
    tokenizer_two = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer_2", revision=args.revision,
    )
    text_encoder_one = CLIPTextModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant,
        torch_dtype=torch.bfloat16,
    )
    text_encoder_two = T5EncoderModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder_2", revision=args.revision, variant=args.variant,
        torch_dtype=torch.bfloat16,
    )

    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision, variant=args.variant,
    )
    flux_transformer = FluxTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="transformer", revision=args.revision, variant=args.variant,
    )

    if args.controlnet_model_name_or_path:
        logger.info("Loading existing controlnet weights")
        flux_controlnet = FluxControlNetModel.from_pretrained(args.controlnet_model_name_or_path)
    else:
        logger.info("Initializing controlnet weights from transformer")
        flux_controlnet = FluxControlNetModel.from_transformer(
            flux_transformer,
            attention_head_dim=flux_transformer.config["attention_head_dim"],
            num_attention_heads=flux_transformer.config["num_attention_heads"],
            num_layers=args.num_double_layers,
            num_single_layers=args.num_single_layers,
        )
    logger.info("All models loaded successfully")

    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler",
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    vae.requires_grad_(False)
    flux_transformer.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    flux_controlnet.train()

    # Build pipeline for prompt encoding.
    # VAE and transformer stay on GPU (used every step); text encoders are
    # managed manually — moved to GPU only when encoding prompts, then back to CPU.
    flux_controlnet_pipeline = FluxControlNetPipeline(
        scheduler=noise_scheduler, vae=vae,
        text_encoder=text_encoder_one, tokenizer=tokenizer_one,
        text_encoder_2=text_encoder_two, tokenizer_2=tokenizer_two,
        transformer=flux_transformer, controlnet=flux_controlnet,
    )
    flux_controlnet_pipeline.to(accelerator.device)

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                i = len(weights) - 1
                while len(weights) > 0:
                    weights.pop()
                    model = models[i]
                    model.save_pretrained(os.path.join(output_dir, "flux_controlnet"))
                    i -= 1

        def load_model_hook(models, input_dir):
            while len(models) > 0:
                model = models.pop()
                load_model = FluxControlNetModel.from_pretrained(input_dir, subfolder="flux_controlnet")
                model.register_to_config(**load_model.config)
                model.load_state_dict(load_model.state_dict())
                del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    if args.enable_npu_flash_attention:
        if is_torch_npu_available():
            flux_transformer.enable_npu_flash_attention()
        else:
            raise ValueError("npu flash attention requires torch_npu extensions.")

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            flux_transformer.enable_xformers_memory_efficient_attention()
            flux_controlnet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available.")

    if args.gradient_checkpointing:
        flux_transformer.enable_gradient_checkpointing()
        flux_controlnet.enable_gradient_checkpointing()

    if unwrap_model(flux_controlnet).dtype != torch.float32:
        raise ValueError(f"Controlnet loaded as {unwrap_model(flux_controlnet).dtype}. Must be float32.")

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    if args.use_8bit_adam and _BITSANDBYTES_OK:
        import bitsandbytes as bnb

        optimizer_class = bnb.optim.AdamW8bit
    elif args.use_8bit_adam:
        logger.warning(
            "bitsandbytes is not usable in this environment; falling back to torch.optim.AdamW. "
            "Run: python flux_env.py  or  pip install nvidia-nvjitlink-cu12 and fix LD_LIBRARY_PATH."
        )
        optimizer_class = torch.optim.AdamW
    else:
        optimizer_class = torch.optim.AdamW

    params_to_optimize = flux_controlnet.parameters()
    if args.use_adafactor:
        from transformers import Adafactor
        optimizer = Adafactor(
            params_to_optimize, lr=args.learning_rate, scale_parameter=False,
            relative_step=False, weight_decay=args.adam_weight_decay,
        )
    else:
        optimizer = optimizer_class(
            params_to_optimize, lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay, eps=args.adam_epsilon,
        )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    vae.to(accelerator.device, dtype=weight_dtype)
    flux_transformer.to(accelerator.device, dtype=weight_dtype)

    # Load RAM model for auto-tagging GT images
    from ram.models.ram_lora import ram as ram_model_fn
    from ram import inference_ram
    ram_transforms = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ram_model = ram_model_fn(pretrained=args.ram_path, pretrained_condition=None, image_size=384, vit='swin_l')
    ram_model.eval()
    ram_model.to(accelerator.device, dtype=torch.float16)
    logger.info(f"RAM model loaded from {args.ram_path}")

    def compute_embeddings_from_prompts(prompt_batch):
        captions = []
        for caption in prompt_batch:
            if random.random() < args.proportion_empty_prompts:
                captions.append("")
            else:
                captions.append(caption)

        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds, text_ids = flux_controlnet_pipeline.encode_prompt(
                captions, prompt_2=captions
            )

        prompt_embeds = prompt_embeds.to(dtype=weight_dtype)
        pooled_prompt_embeds = pooled_prompt_embeds.to(dtype=weight_dtype)
        text_ids = text_ids.to(dtype=weight_dtype)
        text_ids = text_ids.unsqueeze(0).expand(prompt_embeds.shape[0], -1, -1)
        return prompt_embeds, pooled_prompt_embeds, text_ids

    train_dataset = get_train_dataset(args, accelerator)

    validation_samples = []
    if args.validation_jsonl is not None:
        validation_samples = load_validation_samples(
            args.validation_jsonl,
            samples_per_type=args.validation_samples_per_type,
        )

    train_dataset = prepare_train_dataset(train_dataset, accelerator, args)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, collate_fn=collate_fn,
        batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers,
    )

    if args.max_train_steps is None:
        len_train_dataloader_after_sharding = math.ceil(len(train_dataloader) / accelerator.num_processes)
        num_update_steps_per_epoch = math.ceil(len_train_dataloader_after_sharding / args.gradient_accumulation_steps)
        num_training_steps_for_scheduler = args.num_train_epochs * num_update_steps_per_epoch * accelerator.num_processes
    else:
        num_training_steps_for_scheduler = args.max_train_steps * accelerator.num_processes

    lr_scheduler = get_scheduler(
        args.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=num_training_steps_for_scheduler,
        num_cycles=args.lr_num_cycles, power=args.lr_power,
    )

    flux_controlnet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        flux_controlnet, optimizer, train_dataloader, lr_scheduler
    )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if accelerator.is_main_process:
        tracker_config = {
            k: v for k, v in vars(args).items()
            if isinstance(v, (int, float, str, bool, torch.Tensor))
        }
        accelerator.init_trackers(args.tracker_project_name, config=tracker_config)

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step = 0
    first_epoch = 0

    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            dirs = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting fresh.")
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])
            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps), initial=initial_global_step, desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    image_logs = None
    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(flux_controlnet):
                pixel_values = batch["pixel_values"].to(dtype=weight_dtype)

                # VAE encode GT
                pixel_latents_tmp = vae.encode(pixel_values).latent_dist.sample()
                pixel_latents_tmp = (pixel_latents_tmp - vae.config.shift_factor) * vae.config.scaling_factor
                pixel_latents = FluxControlNetPipeline._pack_latents(
                    pixel_latents_tmp, pixel_values.shape[0],
                    pixel_latents_tmp.shape[1], pixel_latents_tmp.shape[2], pixel_latents_tmp.shape[3],
                )

                # VAE encode LQ control
                control_values = batch["conditioning_pixel_values"].to(dtype=weight_dtype)
                control_latents = vae.encode(control_values).latent_dist.sample()
                control_latents = (control_latents - vae.config.shift_factor) * vae.config.scaling_factor
                control_image = FluxControlNetPipeline._pack_latents(
                    control_latents, control_values.shape[0],
                    control_latents.shape[1], control_latents.shape[2], control_latents.shape[3],
                )

                latent_image_ids = FluxControlNetPipeline._prepare_latent_image_ids(
                    batch_size=pixel_latents_tmp.shape[0],
                    height=pixel_latents_tmp.shape[2] // 2,
                    width=pixel_latents_tmp.shape[3] // 2,
                    device=pixel_values.device, dtype=pixel_values.dtype,
                )

                # Extract tags from GT images using RAM
                with torch.no_grad():
                    gt_for_ram = ram_transforms((pixel_values.float() * 0.5 + 0.5).clamp(0, 1))
                    captions = inference_ram(gt_for_ram.to(device=accelerator.device, dtype=torch.float16), ram_model)
                if isinstance(captions, str):
                    captions = [captions]
                prompt_embeds, pooled_prompt_embeds, text_ids = compute_embeddings_from_prompts(captions)

                bsz = pixel_latents.shape[0]
                noise = torch.randn_like(pixel_latents).to(accelerator.device).to(dtype=weight_dtype)

                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme, batch_size=bsz,
                    logit_mean=args.logit_mean, logit_std=args.logit_std, mode_scale=args.mode_scale,
                )
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(device=pixel_latents.device)

                sigmas = get_sigmas(timesteps, n_dim=pixel_latents.ndim, dtype=pixel_latents.dtype)
                noisy_model_input = (1.0 - sigmas) * pixel_latents + sigmas * noise

                if flux_transformer.config.guidance_embeds:
                    guidance_vec = torch.full(
                        (noisy_model_input.shape[0],), args.guidance_scale,
                        device=noisy_model_input.device, dtype=weight_dtype,
                    )
                else:
                    guidance_vec = None

                controlnet_block_samples, controlnet_single_block_samples = flux_controlnet(
                    hidden_states=noisy_model_input,
                    controlnet_cond=control_image,
                    timestep=timesteps / 1000,
                    guidance=guidance_vec,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids[0],
                    img_ids=latent_image_ids,
                    return_dict=False,
                )

                noise_pred = flux_transformer(
                    hidden_states=noisy_model_input,
                    timestep=timesteps / 1000,
                    guidance=guidance_vec,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    controlnet_block_samples=[s.to(dtype=weight_dtype) for s in controlnet_block_samples]
                    if controlnet_block_samples is not None else None,
                    controlnet_single_block_samples=[s.to(dtype=weight_dtype) for s in controlnet_single_block_samples]
                    if controlnet_single_block_samples is not None else None,
                    txt_ids=text_ids[0],
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]

                loss = F.mse_loss(noise_pred.float(), (noise - pixel_latents).float(), reduction="mean")
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(flux_controlnet.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=args.set_grads_to_none)

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if global_step % args.checkpointing_steps == 1:
                    ckpt_root = os.path.join(args.output_dir, "checkpoints")
                    if accelerator.is_main_process:
                        os.makedirs(ckpt_root, exist_ok=True)
                        if args.checkpoints_total_limit is not None:
                            checkpoints = [d for d in os.listdir(ckpt_root) if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                for ckpt in checkpoints[:num_to_remove]:
                                    shutil.rmtree(os.path.join(ckpt_root, ckpt))
                    save_path = os.path.join(ckpt_root, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    logger.info(f"Saved state to {save_path}")

                if validation_samples and global_step % args.validation_steps == 1:
                    if accelerator.is_main_process:
                        image_logs = log_validation(
                            vae=vae, flux_transformer=flux_transformer, flux_controlnet=flux_controlnet,
                            args=args, accelerator=accelerator, weight_dtype=weight_dtype, step=global_step,
                            validation_samples=validation_samples,
                            ram_model=ram_model, ram_transforms_fn=ram_transforms,
                        )
                    accelerator.wait_for_everyone()

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        flux_controlnet = unwrap_model(flux_controlnet)
        save_weight_dtype = torch.float32
        if args.save_weight_dtype == "fp16":
            save_weight_dtype = torch.float16
        elif args.save_weight_dtype == "bf16":
            save_weight_dtype = torch.bfloat16
        flux_controlnet.to(save_weight_dtype)
        if args.save_weight_dtype != "fp32":
            flux_controlnet.save_pretrained(args.output_dir, variant=args.save_weight_dtype)
        else:
            flux_controlnet.save_pretrained(args.output_dir)

        image_logs = None
        if validation_samples:
            image_logs = log_validation(
                vae=vae, flux_transformer=flux_transformer, flux_controlnet=None,
                args=args, accelerator=accelerator, weight_dtype=weight_dtype, step=global_step,
                validation_samples=validation_samples,
                ram_model=ram_model, ram_transforms_fn=ram_transforms, is_final_validation=True,
            )

        if args.push_to_hub:
            save_model_card(
                repo_id, image_logs=image_logs,
                base_model=args.pretrained_model_name_or_path, repo_folder=args.output_dir,
            )
            upload_folder(
                repo_id=repo_id, folder_path=args.output_dir,
                commit_message="End of training", ignore_patterns=["step_*", "epoch_*"],
            )

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)

"""

pip install diffusers==0.35.0 transformers==4.46.0 bitsandbytes peft==0.17.0 tensorboard timm fairscale loralib -i https://mirrors.aliyun.com/pypi/simple
pip install -e '.[dev]'
# --- Use both (syn + real) → output_dir: exp_flux_ir_data-syn+real_bs..._lr..._... ---
cd examples/controlnet
accelerate launch examples/controlnet/train_controlnet_flux_ir.py \
  --pretrained_model_name_or_path=/home/notebook/data/group/zzq/LowLevelLLM/models/diffusion_models/FLUX.1-dev \
  --train_data syn \
  --output_dir=exp_flux_ir \
  --mixed_precision=bf16 \
  --resolution=512 \
  --num_double_layers=4 \
  --num_single_layers=0 \
  --dataloader_num_workers=4 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=1 \
  --learning_rate=5e-5 \
  --lr_scheduler=constant \
  --lr_warmup_steps=500 \
  --use_8bit_adam \
  --max_train_steps=200001 \
  --checkpointing_steps=10000 \
  --validation_steps=10000 \
  -num_validation_images=2 \
  --seed=42

  --use_8bit_adam \

accelerate launch examples/controlnet/train_controlnet_flux_ir.py \
  --pretrained_model_name_or_path=/home/notebook/data/group/zzq/LowLevelLLM/models/diffusion_models/FLUX.1-dev \
  --train_data syn \
  --output_dir=exp_flux_ir \
  --mixed_precision=bf16 \
  --resolution=512 \
  --num_double_layers=4 \
  --num_single_layers=0 \
  --dataloader_num_workers=4 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=1 \
  --learning_rate=5e-5 \
  --lr_scheduler=constant \
  --lr_warmup_steps=500 \
  --max_train_steps=400001 \
  --checkpointing_steps=50000 \
  --validation_steps=10000 \
  --num_validation_images=1 \
  --seed=42

# --- Use only syn → output_dir: exp_flux_ir_data-syn_bs..._lr..._... ---
# accelerate launch examples/controlnet/train_controlnet_flux_ir.py \
#   --train_data syn \
#   ...

# --- Use only real → output_dir: exp_flux_ir_data-real_bs..._lr..._... ---
# accelerate launch examples/controlnet/train_controlnet_flux_ir.py \
#   --train_data real \
#   ...
"""
