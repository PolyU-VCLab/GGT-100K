# flake8: noqa
import argparse
import logging
import os.path as osp
import sys

# Repo root on sys.path when running this file directly (parent of xrestormer/)
_REPO_ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), osp.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

import xrestormer.archs
import xrestormer.data
import xrestormer.models
from basicsr.data import build_dataloader, build_dataset
from basicsr.models import build_model
from basicsr.utils import get_env_info, get_root_logger, get_time_str, make_exp_dirs
from basicsr.utils.options import dict2str, parse_options


def _split_results_dir_from_argv(argv):
    """Extract --results-dir from argv and keep the rest for BasicSR parser."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--results-dir", type=str, default=None)
    known, remaining = parser.parse_known_args(argv)
    return known.results_dir, remaining


def test_pipeline_with_results_dir(root_path):
    results_dir, remaining = _split_results_dir_from_argv(sys.argv[1:])
    # Let BasicSR parse its own args from filtered argv.
    sys.argv = [sys.argv[0]] + remaining
    opt, _ = parse_options(root_path, is_train=False)

    if results_dir:
        results_root = osp.abspath(osp.expanduser(results_dir))
        opt["path"]["results_root"] = results_root
        opt["path"]["log"] = results_root
        opt["path"]["visualization"] = osp.join(results_root, "visualization")

    torch.backends.cudnn.benchmark = True

    make_exp_dirs(opt)
    log_file = osp.join(opt["path"]["log"], f"test_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(logger_name="basicsr", log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))

    test_loaders = []
    for _, dataset_opt in sorted(opt["datasets"].items()):
        test_set = build_dataset(dataset_opt)
        test_loader = build_dataloader(
            test_set, dataset_opt, num_gpu=opt["num_gpu"], dist=opt["dist"], sampler=None, seed=opt["manual_seed"]
        )
        logger.info(f"Number of test images in {dataset_opt['name']}: {len(test_set)}")
        test_loaders.append(test_loader)

    model = build_model(opt)
    for test_loader in test_loaders:
        test_set_name = test_loader.dataset.opt["name"]
        logger.info(f"Testing {test_set_name}...")
        model.validation(test_loader, current_iter=opt["name"], tb_logger=None, save_img=opt["val"]["save_img"])


if __name__ == "__main__":
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    test_pipeline_with_results_dir(root_path)
