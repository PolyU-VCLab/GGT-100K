# flake8: noqa
import os.path as osp
import sys

# 保证可直接运行本文件时能找到包：仓库根目录 = 本文件所在 xrestormer/ 的上一级
_REPO_ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), osp.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import xrestormer.archs
import xrestormer.data
import xrestormer.models
from basicsr.test import test_pipeline

if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    test_pipeline(root_path)
