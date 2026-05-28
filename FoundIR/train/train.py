"""
若报错 ImportError: libGL.so.1：当前环境装了带 GUI 的 opencv-python。在无 OpenGL 的服务器上请执行：
  pip uninstall opencv-python opencv-contrib-python -y
  pip install opencv-python-headless
或系统包：Ubuntu/Debian  apt install -y libgl1
（本仓库 environment.yaml 已改为 opencv-python-headless，新建环境可直接用。）
"""
import os
import sys
import argparse
from src.model import (ResidualDiffusion, Trainer, Unet, UnetRes, set_seed)
from data.combined_dataset import CombinedDataset


def parsr_args():
    parser = argparse.ArgumentParser()
    # 可选位置参数：兼容旧用法 `python train.py 10`；与 `train.py --meta ...` / torchrun 不冲突
    parser.add_argument(
        "sampling_timesteps",
        nargs="?",
        type=int,
        default=10,
        metavar="N",
        help="扩散步采样数（可选位置参数，默认 10）；勿与 --sampling-timesteps 同时使用两个不同值",
    )
    parser.add_argument(
        "--sampling-timesteps",
        type=int,
        default=None,
        dest="sampling_timesteps_kw",
        help="与位置参数 N 二选一；便于 torchrun train.py --sampling-timesteps 20 --meta ...",
    )
    parser.add_argument("--dataroot", type=str, default='./MillionIRData/Train')
    parser.add_argument("--phase", type=str, default='train')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument(
        "--batch_size",
        type=int,
        default=80,
        help="DataLoader 的 batch：在 Trainer 默认 split_batches=True 时为「全局 batch」"
        "（所有 GPU 合计每步样本数），每张卡约为 batch_size / GPU 数，须能整除",
    )
    parser.add_argument(
        "--train-num-steps",
        type=int,
        default=2000000,
        metavar="STEPS",
        help="总训练步数；all training 常用 2000000（也可用环境/脚本覆盖）",
    )
    parser.add_argument('--load_size', type=int, default=268, help='scale images to this size') #572,268
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='crop', help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', action='store_true', help='if specified, do not flip the images for data augmentation')
    parser.add_argument(
        "--meta",
        type=str,
        default='./MillionIRData_train_meta_info.txt',
        help='配对列表：FoundIR 原格式 txt（每行 "GT相对路径, LQ相对路径"，相对 --dataroot）；'
        '或 .jsonl（每行 {"gt":"绝对路径","lq":"绝对路径"}，与 dataroot 无关）',
    )
    parser.add_argument("--bsize", type=int, default=2)
    opt = parser.parse_args()
    if opt.sampling_timesteps_kw is not None:
        opt.sampling_timesteps = opt.sampling_timesteps_kw
    return opt

# 勿覆盖启动脚本/命令行已设置的 CUDA_VISIBLE_DEVICES（例如 train.sh 里只暴露 0,1）；
# 否则 nvidia-smi 上易出现「多卡空转、只有部分卡在用」的错觉。

sys.stdout.flush()
set_seed(10)

save_and_sample_every = 1000

num_samples = 1
sum_scale = 0.01
image_size = 512
condition = True
opt = parsr_args()
sampling_timesteps = opt.sampling_timesteps
train_batch_size = opt.batch_size
print(train_batch_size)

results_folder = "./ckpt_all_multi_only_ours"

dataset = CombinedDataset(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='meta_info')
num_unet = 1
objective = 'pred_res'
test_res_or_noise = "res"
train_num_steps = opt.train_num_steps  # 默认 500000；all training 示例：--train-num-steps 2000000
sum_scale = 0.01
delta_end = 1.4e-3

model = UnetRes(
    dim=64,
    dim_mults=(1, 2, 4, 8),
    num_unet=num_unet,
    condition=condition,
    objective=objective,
    test_res_or_noise = test_res_or_noise
)

diffusion = ResidualDiffusion(
    model,
    image_size=image_size,
    timesteps=1000,           # number of steps
    delta_end = delta_end,
    sampling_timesteps=sampling_timesteps,
    objective=objective,
    loss_type='l1',            # L1 or L2
    condition=condition,
    sum_scale=sum_scale,
    test_res_or_noise = test_res_or_noise,
)

trainer = Trainer(
    diffusion,
    dataset,
    opt,
    train_batch_size=train_batch_size,
    num_samples=num_samples,
    train_lr=1e-4,
    train_num_steps=train_num_steps,         # total training steps
    gradient_accumulate_every=2,    # gradient accumulation steps
    ema_decay=0.995,                # exponential moving average decay
    amp=False,                        # turn on mixed precision
    convert_image_to="RGB",
    results_folder = results_folder,
    condition=condition,
    save_and_sample_every=save_and_sample_every,
    num_unet=num_unet,
)

# train
# trainer.load()
# trainer.load(500) ### load from 50k steps single degradation training
trainer.train()
