# flake8: noqa
import os.path as osp
import sys

# Repo root on sys.path when running this file directly (parent of xrestormer/)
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
