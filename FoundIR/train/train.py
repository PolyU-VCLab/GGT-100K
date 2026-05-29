"""
If you see ImportError: libGL.so.1, the environment likely has GUI opencv-python installed.
On headless servers run:
  pip uninstall opencv-python opencv-contrib-python -y
  pip install opencv-python-headless
Or install system libGL (e.g. Ubuntu/Debian: apt install -y libgl1).
This repo's environment.yaml uses opencv-python-headless for new envs.
"""
import os
import sys

# Repo root (FoundIR/): needed when launched as train/train.py (sys.path[0] is train/, not root).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
from src.model import (ResidualDiffusion, Trainer, Unet, UnetRes, set_seed)
from data.combined_dataset import CombinedDataset


def parsr_args():
    parser = argparse.ArgumentParser()
    # Optional positional N: legacy `python train.py 10`; compatible with --meta / torchrun
    parser.add_argument(
        "sampling_timesteps",
        nargs="?",
        type=int,
        default=10,
        metavar="N",
        help="Diffusion sampling steps (optional positional, default 10); do not set both N and --sampling-timesteps",
    )
    parser.add_argument(
        "--sampling-timesteps",
        type=int,
        default=None,
        dest="sampling_timesteps_kw",
        help="Alternative to positional N; e.g. torchrun train.py --sampling-timesteps 20 --meta ...",
    )
    parser.add_argument("--dataroot", type=str, default='./MillionIRData/Train')
    parser.add_argument("--phase", type=str, default='train')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument(
        "--batch_size",
        type=int,
        default=80,
        help="DataLoader batch size; with split_batches=True this is the global batch "
        "(total samples per step across GPUs); per-GPU batch is batch_size / num_gpus and must divide evenly",
    )
    parser.add_argument(
        "--train-num-steps",
        type=int,
        default=2000000,
        metavar="STEPS",
        help="Total training steps; full training often uses 2000000 (override via env/script)",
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
        help='Pair list: FoundIR txt (each line "GT_rel, LQ_rel" under --dataroot) or '
        '.jsonl (each line {"gt":"abs_path","lq":"abs_path"}, dataroot ignored)',
    )
    parser.add_argument("--bsize", type=int, default=2)
    opt = parser.parse_args()
    if opt.sampling_timesteps_kw is not None:
        opt.sampling_timesteps = opt.sampling_timesteps_kw
    return opt

# Do not override CUDA_VISIBLE_DEVICES set by train.sh / the shell (e.g. only GPUs 0,1).
# Otherwise nvidia-smi may show idle GPUs while training uses a subset.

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
train_num_steps = opt.train_num_steps  # default 2M via argparse; was 500k in older scripts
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
