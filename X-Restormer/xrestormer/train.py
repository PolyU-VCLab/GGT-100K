# flake8: noqa
import os

# Disable wandb before importing torch/tensorboard (avoids sync_tensorboard subprocess issues)
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")

import os.path as osp
import sys

# Repo root on sys.path when running this file directly (parent of xrestormer/)
_REPO_ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), osp.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import xrestormer.archs
import xrestormer.data
import xrestormer.losses
import xrestormer.models
from basicsr.models import lr_scheduler as bs_lr_scheduler
from xrestormer.models import lr_scheduler as xr_lr_scheduler
import torch
from basicsr.models.base_model import BaseModel
from basicsr.train import train_pipeline


def _normalize_distrib_argv() -> None:
    """Map torch.distributed.launch --local-rank= to BasicSR --local_rank."""
    if len(sys.argv) <= 1:
        return
    out = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        a = sys.argv[i]
        if a.startswith("--local-rank="):
            out.append("--local_rank=" + a.split("=", 1)[1])
        elif a == "--local-rank" and i + 1 < len(sys.argv):
            out.append("--local_rank")
            out.append(sys.argv[i + 1])
            i += 1
        else:
            out.append(a)
        i += 1
    sys.argv[:] = out


def _patch_basicsr_optimizers() -> None:
    """Extend BaseModel optimizer support for this repo's configs.

    Some environments ship a BasicSR version where BaseModel only supports Adam,
    while this project configs (including SwinIRModel) use AdamW.
    """

    def _get_optimizer(self, optim_type, params, lr, **kwargs):
        if optim_type == 'Adam':
            return torch.optim.Adam(params, lr, **kwargs)
        if optim_type == 'AdamW':
            return torch.optim.AdamW(params, lr, **kwargs)
        if optim_type == 'Adamax':
            return torch.optim.Adamax(params, lr, **kwargs)
        if optim_type == 'SGD':
            return torch.optim.SGD(params, lr, **kwargs)
        if optim_type == 'ASGD':
            return torch.optim.ASGD(params, lr, **kwargs)
        if optim_type == 'RMSprop':
            return torch.optim.RMSprop(params, lr, **kwargs)
        if optim_type == 'Rprop':
            return torch.optim.Rprop(params, lr, **kwargs)
        raise NotImplementedError(f'optimizer {optim_type} is not supported yet.')

    BaseModel.get_optimizer = _get_optimizer


def _patch_basicsr_schedulers() -> None:
    """Extend BaseModel scheduler support for this repo's configs."""

    def _setup_schedulers(self):
        train_opt = self.opt['train']
        scheduler_type = train_opt['scheduler'].pop('type')
        if scheduler_type in ['MultiStepLR', 'MultiStepRestartLR']:
            for optimizer in self.optimizers:
                self.schedulers.append(bs_lr_scheduler.MultiStepRestartLR(optimizer, **train_opt['scheduler']))
        elif scheduler_type == 'CosineAnnealingRestartLR':
            for optimizer in self.optimizers:
                self.schedulers.append(bs_lr_scheduler.CosineAnnealingRestartLR(optimizer, **train_opt['scheduler']))
        elif scheduler_type == 'CosineAnnealingRestartCyclicLR':
            for optimizer in self.optimizers:
                self.schedulers.append(xr_lr_scheduler.CosineAnnealingRestartCyclicLR(optimizer, **train_opt['scheduler']))
        else:
            raise NotImplementedError(f'Scheduler {scheduler_type} is not implemented yet.')

    BaseModel.setup_schedulers = _setup_schedulers


if __name__ == '__main__':
    _normalize_distrib_argv()
    _patch_basicsr_optimizers()
    _patch_basicsr_schedulers()
    train_pipeline(_REPO_ROOT)
