import os
import sys
import argparse
from pathlib import Path

from data.combined_dataset import CombinedDataset
from src.model import ResidualDiffusion, Trainer, UnetRes, set_seed


def parse_args():
    parser = argparse.ArgumentParser(
        description="FoundIR 测试：GT/LQ 路径对（--meta 为 txt 或 jsonl），可指定权重与结果目录。"
    )
    parser.add_argument(
        "--meta",
        type=str,
        required=True,
        help='配对列表：txt 每行 "GT相对路径, LQ相对路径"（相对 --dataroot）；'
        '或 .jsonl 每行 {"gt":"绝对路径","lq":"绝对路径"}',
    )
    parser.add_argument(
        "--dataroot",
        type=str,
        default="./MillionIRData/Test",
        help="txt 列表时 GT/LQ 的根目录（jsonl 绝对路径时可任意占位）",
    )
    parser.add_argument("--phase", type=str, default="test")
    parser.add_argument(
        "--max_dataset_size",
        type=float,
        default=float("inf"),
        help="限制样本数；默认不限制",
    )
    parser.add_argument("--load_size", type=int, default=256)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--direction", type=str, default="AtoB")
    parser.add_argument(
        "--preprocess",
        type=str,
        default="none",
        help="测试常用 none；与训练 crop 等一致时可改",
    )
    parser.add_argument("--no_flip", type=bool, default=True)
    parser.add_argument("--bsize", type=int, default=2)

    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default="premodel",
        help="含 model-<milestone>.pt 的目录（与训练 save 目录一致）；与 --ckpt 二选一",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="直接指定权重文件路径（如 .../model-2000.pt），若设置则忽略 --ckpt-dir 与 --load-milestone",
    )
    parser.add_argument(
        "--load-milestone",
        type=int,
        default=2000,
        help="加载 <ckpt-dir>/model-<load-milestone>.pt（默认 2000）",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./results",
        help="测试结果（生成图）保存根目录，将自动创建子目录",
    )
    parser.add_argument("--sampling-timesteps", type=int, default=4)
    parser.add_argument(
        "--crop-phase",
        type=str,
        default="im2overlap",
        choices=("im2overlap", "weight", "none"),
        help="大图分块：im2overlap（默认）| weight | none 整图",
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
        print(f"[test] 错误：找不到 meta 文件: {meta_path}", file=sys.stderr)
        sys.exit(1)

    if opt.ckpt:
        ckpt_path = Path(opt.ckpt).expanduser().resolve()
    else:
        ckpt_path = Path(opt.ckpt_dir).expanduser().resolve() / f"model-{opt.load_milestone}.pt"
    if not ckpt_path.is_file():
        print(f"[test] 错误：找不到权重: {ckpt_path}", file=sys.stderr)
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

    # 初始化时 results_folder 仅用于 load 路径前缀；加载后改为 --results-dir 写结果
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
    print(f"[test] 权重: {ckpt_path}")
    print(f"[test] 结果保存目录: {out_dir}")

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
