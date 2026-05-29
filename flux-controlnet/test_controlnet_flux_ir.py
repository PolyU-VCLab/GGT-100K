#!/usr/bin/env python
# coding=utf-8
"""
Inference script for the Flux ControlNet IR experiments.

By default this script evaluates two JSONL manifests with four checkpoints. For
better load balance, all workers move through one dataset/degradation group at a
time. On an 8-GPU machine, each of the four methods gets two GPUs and splits the
current degradation group's images between those two workers.

Output layout:
    <output_dir>/<test_name>/<degradation_type>/<method_code>/<image_basename>.png

Example:
    python examples/controlnet/test_controlnet_flux_ir.py --num_workers 8

You can also launch it with torchrun:
    torchrun --nproc_per_node=8 examples/controlnet/test_controlnet_flux_ir.py
"""

import argparse
from collections import OrderedDict
import gc
import json
import os
import re
import socket
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence


from ram_bootstrap import ensure_ram_on_path

ensure_ram_on_path()

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from diffusers.models.controlnets.controlnet_flux import FluxControlNetModel
from diffusers.pipelines.flux.pipeline_flux_controlnet import FluxControlNetPipeline


DEFAULT_PRETRAINED_MODEL = None
DEFAULT_RAM_PATH = None


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    manifest: str


@dataclass(frozen=True)
class ModelSpec:
    method: str
    checkpoint: str


@dataclass(frozen=True)
class ModelAssignment:
    model: ModelSpec
    model_index: int
    shard_index: int
    num_shards: int


DATASETS: Sequence[DatasetSpec] = ()
MODELS: Sequence[ModelSpec] = ()


def parse_args():
    parser = argparse.ArgumentParser(description="Run Flux ControlNet IR inference on the fixed test matrix.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=DEFAULT_PRETRAINED_MODEL,
        help="Path to the base FLUX.1-dev model used during training.",
    )
    parser.add_argument("--ram_path", type=str, default=DEFAULT_RAM_PATH, help="Path to RAM model weights.")
    parser.add_argument("--output_dir", type=str, default="test_results_flux_ir", help="Root directory for outputs.")
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="A single JSONL manifest to evaluate (each line must contain at least key 'lq').",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="A single ControlNet checkpoint directory (or a checkpoint-xxxx directory).",
    )
    parser.add_argument(
        "--method_name",
        type=str,
        default="flux_controlnet",
        help="Method name used as output subfolder.",
    )
    parser.add_argument(
        "--long_side",
        type=int,
        default=1024,
        help="Resize the long side of each input image to this size before inference.",
    )
    parser.add_argument(
        "--size_multiple",
        type=int,
        default=16,
        help="Round resized dimensions to a multiple of this value for Flux latent packing.",
    )
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--controlnet_conditioning_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of local GPU worker processes. Defaults to min(available GPUs, 8 workers). Ignored under torchrun.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Recompute images that already exist.")
    parser.add_argument("--disable_progress", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args()


def resolve_specs_from_args(args):
    """Build DATASETS and MODELS from CLI args (open-source friendly)."""
    if args.manifest and args.checkpoint:
        datasets = (DatasetSpec(name="test", manifest=args.manifest),)
        models = (ModelSpec(method=args.method_name, checkpoint=args.checkpoint),)
        return datasets, models
    raise ValueError(
        "Please provide --manifest and --checkpoint for single-run inference."
    )


def resolve_controlnet_path(checkpoint_path: str) -> str:
    checkpoint = Path(checkpoint_path)
    nested = checkpoint / "flux_controlnet"
    if nested.is_dir():
        return str(nested)
    return str(checkpoint)


def round_to_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def resize_long_side_to_1024(image: Image.Image, long_side: int, multiple: int) -> Image.Image:
    """Resize long side to ``long_side`` and keep both dimensions processable by Flux."""
    width, height = image.size
    scale = long_side / max(width, height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    if width >= height:
        new_width = long_side
        new_height = round_to_multiple(new_height, multiple)
    else:
        new_height = long_side
        new_width = round_to_multiple(new_width, multiple)

    return image.resize((new_width, new_height), Image.LANCZOS)


def safe_path_component(value: str) -> str:
    value = str(value).strip() or "unknown"
    value = value.replace(os.sep, "_")
    if os.altsep:
        value = value.replace(os.altsep, "_")
    return re.sub(r"[^0-9A-Za-z._+-]+", "_", value)


def load_manifest(jsonl_path: str) -> List[dict]:
    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "lq" not in item:
                raise ValueError(f"Missing key 'lq' in {jsonl_path} at line {line_no}")
            samples.append(item)
    return samples


def group_samples_by_degradation(samples: Sequence[dict]):
    grouped = OrderedDict()
    for sample in samples:
        deg_type = sample.get("type", "unknown")
        grouped.setdefault(deg_type, []).append(sample)
    return grouped


def load_pipeline(args, model: ModelSpec, device: torch.device):
    controlnet_path = resolve_controlnet_path(model.checkpoint)
    controlnet = FluxControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.bfloat16)
    pipeline = FluxControlNetPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        controlnet=controlnet,
        torch_dtype=torch.bfloat16,
    )
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def load_ram(ram_path: str, device: torch.device):
    from ram.models.ram_lora import ram as ram_model_fn

    model = ram_model_fn(pretrained=ram_path, pretrained_condition=None, image_size=384, vit="swin_l")
    model.eval()
    model.to(device, dtype=torch.float16)
    return model


def get_ram_tags(image: Image.Image, ram_model, ram_preprocess, device: torch.device) -> str:
    from ram import inference_ram

    with torch.no_grad():
        img_tensor = transforms.ToTensor()(image).unsqueeze(0)
        img_tensor = ram_preprocess(img_tensor).to(device, dtype=torch.float16)
        tags = inference_ram(img_tensor, ram_model)
    return tags[0] if isinstance(tags, list) else tags


def autocast_context(device: torch.device):
    return torch.autocast(device.type) if device.type == "cuda" else nullcontext()


def get_model_assignment(rank: int, world_size: int) -> ModelAssignment:
    model_index = rank % len(MODELS)
    model_ranks = [worker_rank for worker_rank in range(world_size) if worker_rank % len(MODELS) == model_index]
    return ModelAssignment(
        model=MODELS[model_index],
        model_index=model_index,
        shard_index=model_ranks.index(rank),
        num_shards=len(model_ranks),
    )


def iter_shard(samples: Sequence[dict], shard_index: int, num_shards: int):
    for sample_idx, sample in enumerate(samples):
        if sample_idx % num_shards == shard_index:
            yield sample


def distributed_barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def run_sample_group(
    args,
    dataset: DatasetSpec,
    deg_type: str,
    samples: Sequence[dict],
    assignment: ModelAssignment,
    pipeline,
    ram_model,
    ram_preprocess,
    rank: int,
    device: torch.device,
):
    safe_deg_type = safe_path_component(deg_type)
    shard_samples = list(iter_shard(samples, assignment.shard_index, assignment.num_shards))
    desc = f"{dataset.name}/{safe_deg_type}/{assignment.model.method}"
    progress = tqdm(shard_samples, desc=desc, position=rank, disable=args.disable_progress)
    generator = torch.Generator(device=device).manual_seed(
        args.seed + assignment.model_index * 100000 + assignment.shard_index
    )

    for sample in progress:
        lq_path = sample["lq"]
        filename = f"{Path(lq_path).stem}.png"
        output_path = Path(args.output_dir) / dataset.name / safe_deg_type / assignment.model.method / filename
        if output_path.exists() and not args.overwrite:
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        lq_image = Image.open(lq_path).convert("RGB")
        original_size = lq_image.size
        control_image = resize_long_side_to_1024(lq_image, args.long_side, args.size_multiple)
        prompt = get_ram_tags(control_image, ram_model, ram_preprocess, device)

        with torch.inference_mode():
            prompt_embeds, pooled_prompt_embeds, _ = pipeline.encode_prompt(prompt, prompt_2=prompt)
            with autocast_context(device):
                result = pipeline(
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    control_image=control_image,
                    height=control_image.height,
                    width=control_image.width,
                    num_inference_steps=args.num_inference_steps,
                    controlnet_conditioning_scale=args.controlnet_conditioning_scale,
                    guidance_scale=args.guidance_scale,
                    generator=generator,
                ).images[0]

        result = result.resize(original_size, Image.LANCZOS)
        result.save(output_path)


def run_all_groups(args, rank: int, world_size: int, device: torch.device):
    assignment = get_model_assignment(rank, world_size)
    print(
        f"[rank {rank}] Assigned {assignment.model.method} "
        f"shard {assignment.shard_index + 1}/{assignment.num_shards}",
        flush=True,
    )
    print(f"[rank {rank}] Loading {assignment.model.method} from {assignment.model.checkpoint}", flush=True)
    pipeline = load_pipeline(args, assignment.model, device)

    print(f"[rank {rank}] Loading RAM from {args.ram_path}", flush=True)
    ram_model = load_ram(args.ram_path, device)
    ram_preprocess = transforms.Compose(
        [
            transforms.Resize((384, 384)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    for dataset in DATASETS:
        grouped_samples = group_samples_by_degradation(load_manifest(dataset.manifest))
        for deg_type, samples in grouped_samples.items():
            if rank == 0:
                print(
                    f"\nRunning {dataset.name}/{safe_path_component(deg_type)} "
                    f"with {world_size} GPU workers ({len(samples)} images per method).",
                    flush=True,
                )
            distributed_barrier()
            run_sample_group(
                args=args,
                dataset=dataset,
                deg_type=deg_type,
                samples=samples,
                assignment=assignment,
                pipeline=pipeline,
                ram_model=ram_model,
                ram_preprocess=ram_preprocess,
                rank=rank,
                device=device,
            )
            distributed_barrier()

    del pipeline, ram_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[rank {rank}] Finished all assigned shards for {assignment.model.method}", flush=True)


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def init_distributed(rank: int, world_size: int, init_method: str = None):
    if world_size <= 1 or dist.is_initialized():
        return
    if init_method is None:
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    else:
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size, init_method=init_method)


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def worker_main(rank: int, world_size: int, args, init_method: str = None):
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cpu")

    init_distributed(rank, world_size, init_method)
    try:
        run_all_groups(args, rank, world_size, device)
    finally:
        cleanup_distributed()


def launched_by_torchrun() -> bool:
    return all(name in os.environ for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))


def main():
    args = parse_args()

    # Open-source friendly single-run mode.
    global DATASETS, MODELS
    DATASETS, MODELS = resolve_specs_from_args(args)

    if not args.pretrained_model_name_or_path:
        raise ValueError("--pretrained_model_name_or_path is required")

    if launched_by_torchrun():
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if world_size < len(MODELS):
            raise ValueError(f"Need at least {len(MODELS)} workers to run; got {world_size}.")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")

        init_distributed(rank, world_size)
        try:
            run_all_groups(args, rank, world_size, device)
        finally:
            cleanup_distributed()
        return

    available_gpus = torch.cuda.device_count()
    if args.num_workers is None:
        num_workers = min(8, available_gpus) if available_gpus else 1
    else:
        num_workers = args.num_workers

    if available_gpus and num_workers > available_gpus:
        raise ValueError(f"Requested {num_workers} workers but only {available_gpus} CUDA devices are visible.")
    if num_workers < 1:
        raise ValueError("--num_workers must be >= 1")
    if num_workers < len(MODELS):
        raise ValueError(f"Need at least {len(MODELS)} workers to run; got {num_workers}.")

    print(
        f"Launching {num_workers} worker(s). "
        f"Each dataset/degradation group will use all workers concurrently.",
        flush=True,
    )
    if num_workers == 1:
        worker_main(0, 1, args)
    else:
        init_method = f"tcp://127.0.0.1:{get_free_port()}"
        mp.spawn(worker_main, args=(num_workers, args, init_method), nprocs=num_workers, join=True)


if __name__ == "__main__":
    main()
