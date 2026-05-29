import os
import sys

_REPO_ROOT = os.path.abspath(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
from pathlib import Path

from data.combined_dataset import CombinedDataset
from src.model import ResidualDiffusion, Trainer, UnetRes, set_seed


def parse_args():
    parser = argparse.ArgumentParser(
        description="FoundIR inference: GT/LQ pairs via --meta (txt or jsonl); set checkpoint and output dir."
    )
    parser.add_argument(
        "--meta",
        type=str,
        required=True,
        help='Pair list: txt lines "GT_rel, LQ_rel" under --dataroot; or jsonl {"gt":"abs","lq":"abs"} per line',
    )
    parser.add_argument(
        "--dataroot",
        type=str,
        default="./MillionIRData/Test",
        help="Root for txt lists (placeholder ok when jsonl uses absolute paths)",
    )
    parser.add_argument("--phase", type=str, default="test")
    parser.add_argument(
        "--max_dataset_size",
        type=float,
        default=float("inf"),
        help="Cap number of samples (default: no limit)",
    )
    parser.add_argument("--load_size", type=int, default=256)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--direction", type=str, default="AtoB")
    parser.add_argument(
        "--preprocess",
        type=str,
        default="none",
        help="Preprocess mode; inference often uses none; match training if needed",
    )
    parser.add_argument("--no_flip", type=bool, default=True)
    parser.add_argument("--bsize", type=int, default=2)

    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default="premodel",
        help="Directory with model-<milestone>.pt (training save dir); use --ckpt instead if preferred",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Direct path to weights (e.g. model-2000.pt); ignores --ckpt-dir and --load-milestone",
    )
    parser.add_argument(
        "--load-milestone",
        type=int,
        default=2000,
        help="Load <ckpt-dir>/model-<load-milestone>.pt (default 2000)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./results",
        help="Root directory for restored images (subdirs created as needed)",
    )
    parser.add_argument("--sampling-timesteps", type=int, default=4)
    parser.add_argument(
        "--crop-phase",
        type=str,
        default="im2overlap",
        choices=("im2overlap", "weight", "none"),
        help="Large-image tiling: im2overlap (default) | weight | none (full image)",
    )
    parser.add_argument("--test-crop-size", type=int, default=1024)
    parser.add_argument("--test-crop-stride", type=int, default=512)

    return parser.parse_args()


def main():
    sys.stdout.flush()
    set_seed(10)

    opt = parse_args()

    meta_path = Path(opt.meta).expanduser()
    if not meta_path.is_file():
        print(f"[test] Error: meta file not found: {meta_path}", file=sys.stderr)
        sys.exit(1)

    if opt.ckpt:
        ckpt_path = Path(opt.ckpt).expanduser().resolve()
    else:
        ckpt_path = Path(opt.ckpt_dir).expanduser().resolve() / f"model-{opt.load_milestone}.pt"
    if not ckpt_path.is_file():
        print(f"[test] Error: checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    save_and_sample_every = 1000
    train_num_steps = 100000
    condition = True
    train_batch_size = 1
    num_samples = 1
    image_size = 1024

    num_unet = 1
    objective = "pred_res"
    test_res_or_noise = "res"
    sampling_timesteps = opt.sampling_timesteps
    sum_scale = 0.01
    ddim_sampling_eta = 0.0
    delta_end = 1.4e-3

    dataset = CombinedDataset(
        opt,
        image_size,
        augment_flip=False,
        equalizeHist=True,
        crop_patch=False,
        generation=False,
        task="meta_info",
    )

    model = UnetRes(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_unet=num_unet,
        condition=condition,
        objective=objective,
        test_res_or_noise=test_res_or_noise,
    )
    diffusion = ResidualDiffusion(
        model,
        image_size=image_size,
        timesteps=1000,
        delta_end=delta_end,
        sampling_timesteps=sampling_timesteps,
        ddim_sampling_eta=ddim_sampling_eta,
        objective=objective,
        loss_type="l1",
        condition=condition,
        sum_scale=sum_scale,
        test_res_or_noise=test_res_or_noise,
    )

    # results_folder is only a load-path prefix at init; outputs go to --results-dir after load
    trainer = Trainer(
        diffusion,
        dataset,
        opt,
        train_batch_size=train_batch_size,
        num_samples=num_samples,
        train_lr=2e-4,
        train_num_steps=train_num_steps,
        gradient_accumulate_every=2,
        ema_decay=0.995,
        amp=False,
        convert_image_to="RGB",
        results_folder=str(ckpt_path.parent),
        condition=condition,
        save_and_sample_every=save_and_sample_every,
        num_unet=num_unet,
    )

    if not trainer.accelerator.is_local_main_process:
        return

    if opt.ckpt:
        trainer.load(checkpoint_path=str(ckpt_path))
    else:
        trainer.load(milestone=opt.load_milestone)

    out_dir = Path(opt.results_dir).expanduser().resolve()
    trainer.set_results_folder(str(out_dir))
    print(f"[test] checkpoint: {ckpt_path}")
    print(f"[test] output dir: {out_dir}")

    crop_phase = None if opt.crop_phase == "none" else opt.crop_phase
    if crop_phase is None:
        trainer.test(last=True)
    elif crop_phase == "weight":
        trainer.test(
            last=True,
            crop_phase="weight",
            crop_size=opt.test_crop_size,
            crop_stride=opt.test_crop_stride,
        )
    else:
        trainer.test(
            last=True,
            crop_phase="im2overlap",
            crop_size=opt.test_crop_size,
            crop_stride=opt.test_crop_stride,
        )


if __name__ == "__main__":
    main()
