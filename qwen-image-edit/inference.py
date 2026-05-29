"""
Batch inference for Qwen-Image-Edit-2511 + LoRA (same setup as 4kSR.py).

Input images are resized so the long side matches --long_edge (default 1024), aspect
ratio preserved; model output is resized back to the original width x height.

Single GPU:
  python inference.py --input_dir ... --output_dir ... --pretrained_model ... --lora_model ...

JSON / JSONL input (--input_dir points to a .json or .jsonl file):
  Each line is one JSON object with keys "lq" (image path), "prompt", and "type" (subfolder name).
  Outputs go to output_dir/<type>/basename_pred.ext, or output_dir/<type>/<method_name>/...
  when --method_name is set (e.g. baseline vs ours2_417).

Folder input with --recursive and --method_name (RealLQ_dataset_GGT style):
  If images live under input_dir/RealLQ_haze/..., outputs go to
  output_dir/RealLQ_haze/<method_name>/..._pred.ext

Multi-GPU (one full pipeline per GPU, split images by index):
  torchrun --standalone --nproc_per_node=4 inference.py \\
      --input_dir ... --output_dir ... --pretrained_model ... --lora_model ...
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
from pathlib import Path

import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

try:
    _RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:
    _RESAMPLE = Image.LANCZOS


def resize_long_edge_to(
    image: Image.Image, long_edge: int
) -> tuple[Image.Image, tuple[int, int]]:
    """
    Scale so max(width, height) == long_edge, aspect ratio unchanged.
    Returns (resized_image, original_size as (width, height)).
    """
    orig_w, orig_h = image.size
    m = max(orig_w, orig_h)
    if m <= 0:
        raise ValueError("Invalid image dimensions")
    if m == long_edge:
        return image.copy(), (orig_w, orig_h)
    scale = long_edge / m
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))
    return image.resize((new_w, new_h), _RESAMPLE), (orig_w, orig_h)


def resize_to_original_size(
    image: Image.Image, orig_size: tuple[int, int]
) -> Image.Image:
    """Resize model output back to original (width, height)."""
    ow, oh = orig_size
    if image.size == (ow, oh):
        return image
    return image.resize((ow, oh), _RESAMPLE)


def collect_images(root: Path, recursive: bool) -> list[Path]:
    root = root.resolve()
    if not root.is_dir():
        return []
    paths: list[Path] = []
    if recursive:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(p)
    else:
        for p in root.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(p)
    paths.sort()
    return paths


def _sanitize_type_folder(name: str) -> str:
    """Filesystem-safe subfolder name under output_dir for JSON \"type\" field."""
    s = str(name).strip()
    if not s:
        return "default"
    for c in '/\\:*?"<>|':
        s = s.replace(c, "_")
    s = re.sub(r"\s+", " ", s).strip()
    return s or "default"


def load_json_jobs(path: Path) -> list[dict]:
    """
    Load a list of job dicts from JSONL (one JSON object per line) or a JSON array file.
    """
    path = path.expanduser().resolve()
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    stripped = raw.lstrip()
    if stripped.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Top-level JSON in {path} must be an array, got {type(data)}")
        return [x for x in data if isinstance(x, dict)]
    jobs: list[dict] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{line_no}: invalid JSON line: {e}") from e
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no}: each line must be a JSON object")
        jobs.append(obj)
    return jobs


def is_json_input_file(path: Path) -> bool:
    p = path.expanduser().resolve()
    return p.is_file() and p.suffix.lower() in (".json", ".jsonl")


def resolve_lora_path(
    lora_path: str, weight_name: str | None
) -> tuple[str, str | None]:
    """Return (folder_or_repo, weight_name) for pipeline.load_lora_weights."""
    p = Path(lora_path).expanduser().resolve()
    if p.is_file():
        if p.suffix.lower() != ".safetensors":
            raise ValueError(
                f"--lora_model points to a file but is not .safetensors: {p}"
            )
        folder = str(p.parent)
        wn = p.name
        return folder, wn
    if not p.is_dir():
        raise FileNotFoundError(f"LoRA path not found: {p}")
    folder = str(p)
    wn = weight_name or "pytorch_lora_weights.safetensors"
    return folder, wn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QwenImageEditPlus + LoRA on all images under a folder."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Folder of input images, or a .json/.jsonl manifest (per-line: lq, prompt, type).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Folder to save predictions (created if missing).",
    )
    parser.add_argument(
        "--pretrained_model",
        type=str,
        required=True,
        help="Base model path (local dir for Qwen-Image-Edit-2511).",
    )
    parser.add_argument(
        "--lora_model",
        type=str,
        required=True,
        help="LoRA: local directory containing safetensors, or full path to .safetensors.",
    )
    parser.add_argument(
        "--lora_weight_name",
        type=str,
        default=None,
        help="When --lora_model is a directory, filename inside it (default: pytorch_lora_weights.safetensors).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Restore this image to a clean and clear state. The image may be degraded by "
            "noise, blurring, compression artifacts, or combinations of these."
        ),
    )
    parser.add_argument("--negative_prompt", type=str, default=" ")
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--num_inference_steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Scan subfolders for images.",
    )
    parser.add_argument(
        "--method_name",
        type=str,
        default=None,
        help=(
            "If set, organize outputs as output_dir/<category>/<method_name>/... "
            "For folder input, <category> is the first relative path segment under "
            "--input_dir (e.g. RealLQ_haze). Use separate runs with method_name=baseline "
            "vs ours2_417 to mirror RealLQ_dataset_GGT layout."
        ),
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Pass local_files_only=True when loading the base model (offline).",
    )
    parser.add_argument(
        "--long_edge",
        type=int,
        default=1024,
        help=(
            "Before inference, resize input so max(width,height) equals this value "
            "(aspect ratio preserved). Output is resized back to the original pixel size."
        ),
    )
    return parser.parse_args()


def _infer_dist_env() -> tuple[int, int, int]:
    """Return (rank, world_size, local_rank). Single-process if WORLD_SIZE unset."""
    if "WORLD_SIZE" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        return rank, world_size, local_rank
    return 0, 1, 0


def load_lora_weights_compat(pipeline, lora_folder: str, lora_weight: str | None) -> None:
    """
    Load LoRA weights with backward compatibility for PEFT versions that do not
    support newer config keys (e.g., `alora_invocation_tokens`).
    """
    try:
        pipeline.load_lora_weights(lora_folder, weight_name=lora_weight)
        return
    except TypeError as exc:
        if "LoraConfig" not in str(exc):
            raise

    from peft import LoraConfig
    from diffusers.utils import peft_utils as _peft_utils
    from diffusers.loaders import peft as _loaders_peft

    allowed = set(inspect.signature(LoraConfig.__init__).parameters.keys())
    original_create_utils = _peft_utils._create_lora_config
    original_create_loader = _loaders_peft._create_lora_config

    def _create_lora_config_compat(
        state_dict,
        network_alphas,
        metadata,
        rank_pattern_dict,
        is_unet=True,
        model_state_dict=None,
        adapter_name=None,
    ):
        # Rebuild kwargs exactly like diffusers, then drop unsupported keys.
        if metadata is not None:
            lora_config_kwargs = dict(metadata)
        else:
            lora_config_kwargs = _peft_utils.get_peft_kwargs(
                rank_pattern_dict,
                network_alpha_dict=network_alphas,
                peft_state_dict=state_dict,
                is_unet=is_unet,
                model_state_dict=model_state_dict,
                adapter_name=adapter_name,
            )

        _peft_utils._maybe_raise_error_for_ambiguous_keys(lora_config_kwargs)
        filtered_kwargs = {k: v for k, v in lora_config_kwargs.items() if k in allowed}
        return LoraConfig(**filtered_kwargs)

    _peft_utils._create_lora_config = _create_lora_config_compat
    _loaders_peft._create_lora_config = _create_lora_config_compat
    try:
        pipeline.load_lora_weights(lora_folder, weight_name=lora_weight)
    finally:
        _peft_utils._create_lora_config = original_create_utils
        _loaders_peft._create_lora_config = original_create_loader


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank = _infer_dist_env()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    use_json_manifest = is_json_input_file(input_dir)
    if use_json_manifest:
        jobs = load_json_jobs(input_dir)
        if not jobs:
            raise SystemExit(f"No entries in manifest {input_dir}")
    else:
        jobs = None

    if torch.cuda.is_available() and world_size > 1:
        torch.cuda.set_device(local_rank)

    if world_size > 1 and not torch.cuda.is_available():
        raise SystemExit("Multi-GPU inference requires CUDA (use torchrun with GPUs).")

    device = (
        torch.device(f"cuda:{local_rank}")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if not use_json_manifest:
        images = collect_images(input_dir, args.recursive)
        if not images:
            raise SystemExit(f"No images found under {input_dir}")
    else:
        images = []  # unused in JSON mode

    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        args.pretrained_model,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    )
    if device.type == "cuda":
        pipeline.to(torch.bfloat16)
        pipeline.to(device)
    else:
        pipeline.to(dtype)
        pipeline.to(device)

    if args.lora_model != "None":
        lora_folder, lora_weight = resolve_lora_path(args.lora_model, args.lora_weight_name)
        load_lora_weights_compat(pipeline, lora_folder, lora_weight)

    rel_root = input_dir
    n_mine = 0
    if use_json_manifest:
        assert jobs is not None
        total = len(jobs)
        for idx, job in enumerate(jobs):
            if idx % world_size != rank:
                continue
            n_mine += 1
            lq = job.get("lq")
            if lq is None:
                raise ValueError(f"Manifest entry {idx} missing required key 'lq': {job!r}")
            prompt = job.get("prompt", args.prompt)
            type_name = _sanitize_type_folder(job.get("type", "default"))

            img_path = Path(str(lq)).expanduser().resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"Manifest entry {idx}: lq not found: {img_path}")

            stem = img_path.stem
            suffix = img_path.suffix if img_path.suffix else ".png"
            if args.method_name:
                method_seg = _sanitize_type_folder(args.method_name)
                out_dir = output_dir / type_name / method_seg
            else:
                out_dir = output_dir / type_name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{stem}_pred{suffix}"

            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(args.seed) + idx)

            image = Image.open(img_path).convert("RGB")
            model_image, orig_size = resize_long_edge_to(image, args.long_edge)
            inputs = {
                "image": model_image,
                "prompt": prompt,
                "generator": gen,
                "true_cfg_scale": args.true_cfg_scale,
                "negative_prompt": args.negative_prompt,
                "num_inference_steps": args.num_inference_steps,
            }
            with torch.inference_mode():
                output = pipeline(**inputs)
                output_image = output.images[0]
            output_image = resize_to_original_size(output_image, orig_size)
            output_image.save(out_file)
            print(f"[rank {rank}] saved: {out_file}", flush=True)

        print(
            f"[rank {rank}] done, {n_mine}/{total} manifest row(s) on this GPU",
            flush=True,
        )
    else:
        method_seg = (
            _sanitize_type_folder(args.method_name) if args.method_name else None
        )
        for idx, img_path in enumerate(images):
            if idx % world_size != rank:
                continue
            n_mine += 1
            rel = img_path.relative_to(rel_root)
            if method_seg is not None:
                parts = rel.parts
                if len(parts) >= 2:
                    category = parts[0]
                    rest = Path(*parts[1:])
                elif len(parts) == 1:
                    cand = rel_root.name
                    category = cand if cand.startswith("RealLQ_") else "default"
                    rest = Path(parts[0])
                else:
                    category = "default"
                    rest = rel
                out_dir = output_dir / category / method_seg
                out_dir.mkdir(parents=True, exist_ok=True)
                if rest.parts:
                    out_file = out_dir / rest.with_name(
                        f"{rest.stem}_pred{rest.suffix or '.png'}"
                    )
                else:
                    out_file = out_dir / f"{rel.stem}_pred{rel.suffix or '.png'}"
            else:
                out_path = output_dir / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                stem = out_path.stem
                suffix = out_path.suffix if out_path.suffix else ".png"
                out_file = out_path.parent / f"{stem}_pred{suffix}"

            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(args.seed) + idx)

            image = Image.open(img_path).convert("RGB")
            model_image, orig_size = resize_long_edge_to(image, args.long_edge)
            inputs = {
                "image": model_image,
                "prompt": args.prompt,
                "generator": gen,
                "true_cfg_scale": args.true_cfg_scale,
                "negative_prompt": args.negative_prompt,
                "num_inference_steps": args.num_inference_steps,
            }
            with torch.inference_mode():
                output = pipeline(**inputs)
                output_image = output.images[0]
            output_image = resize_to_original_size(output_image, orig_size)
            output_image.save(out_file)
            print(f"[rank {rank}] saved: {out_file}", flush=True)

        print(f"[rank {rank}] done, {n_mine}/{len(images)} image(s) on this GPU", flush=True)


if __name__ == "__main__":
    main()
