# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from BasicSR / SizePairedImageDataset — JSONL paired list
# ------------------------------------------------------------------------
"""Load pairs from JSONL; each line needs gt/lq absolute paths (~ allowed); extra fields like prompt are ignored."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import cv2
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor, bgr2ycbcr
from basicsr.utils.registry import DATASET_REGISTRY
from torch.utils import data as data
from torchvision.transforms.functional import normalize


def padding(img_lq, img_gt, gt_size):
    h, w, _ = img_lq.shape
    h_pad = max(0, gt_size - h)
    w_pad = max(0, gt_size - w)
    if h_pad == 0 and w_pad == 0:
        return img_lq, img_gt
    img_lq = cv2.copyMakeBorder(img_lq, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
    img_gt = cv2.copyMakeBorder(img_gt, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
    return img_lq, img_gt


def _normalize_abs_path(stored: str, *, jsonl_label: str, line_no: int, field: str) -> str:
    """expanduser + normpath; path must be absolute after normalization."""
    s = (stored or "").strip()
    if not s:
        raise ValueError(f"{jsonl_label}:L{line_no}: empty '{field}'")
    p = os.path.normpath(os.path.expanduser(s))
    if not os.path.isabs(p):
        raise ValueError(
            f"{jsonl_label}:L{line_no}: '{field}' must be an absolute path, got: {stored!r}"
        )
    return p


def _load_pairs_from_jsonl(jsonl_file: str) -> list[dict]:
    path = Path(jsonl_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"jsonl_file not found: {path}")
    label = str(path)
    pairs: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{label}:L{line_no}: line is not a JSON object")
            gt_s, lq_s = obj.get("gt"), obj.get("lq")
            if not isinstance(gt_s, str) or not isinstance(lq_s, str):
                raise ValueError(f"{label}:L{line_no}: need string fields 'gt' and 'lq'")
            gt_path = _normalize_abs_path(gt_s, jsonl_label=label, line_no=line_no, field="gt")
            lq_path = _normalize_abs_path(lq_s, jsonl_label=label, line_no=line_no, field="lq")
            sample_type = obj.get("type", "unknown")
            if not isinstance(sample_type, str):
                sample_type = str(sample_type)
            sample_type = sample_type.strip() or "unknown"
            pairs.append({"gt_path": gt_path, "lq_path": lq_path, "sample_type": sample_type})
    if not pairs:
        raise ValueError(f"No valid entries in {path}")
    return pairs


@DATASET_REGISTRY.register()
class JsonlPairedImageDataset(data.Dataset):
    """
    GT/LQ paths from JSONL; each line uses absolute gt/lq paths (~ for home allowed).

    Args (opt):
        jsonl_file (str): JSONL path; each line at least {"gt","lq"}; "prompt" optional (unused in training).
        io_backend: BasicSR backend, usually {type: disk}.
        phase: 'train' | 'val'.
        gt_size, use_hflip, use_rot, scale, mean, std, color: same as SizePairedImageDataset.

        dataroot_gt / dataroot_lq may be kept as placeholders; this class ignores them.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt["io_backend"].copy()
        self.mean = opt.get("mean")
        self.std = opt.get("std")

        if "jsonl_file" not in opt or not opt["jsonl_file"]:
            raise ValueError("JsonlPairedImageDataset requires opt['jsonl_file']")

        self.paths = _load_pairs_from_jsonl(opt["jsonl_file"])
        # On decode failure during training (e.g. libpng CRC), retry another sample
        self._decode_retry = int(opt.get("decode_retry", 32))

    def __getitem__(self, index):
        if self.file_client is None:
            backend_type = self.io_backend_opt.pop("type")
            self.file_client = FileClient(backend_type, **self.io_backend_opt)

        scale = self.opt["scale"]
        phase = self.opt["phase"]
        n = len(self.paths)
        # getattr: tolerate stale images missing _decode_retry on __init__
        decode_retry = int(getattr(self, "_decode_retry", self.opt.get("decode_retry", 32)))
        max_tries = max(1, decode_retry) if phase == "train" else 1
        last_pair: tuple[str, str] | None = None

        for _ in range(max_tries):
            idx = index if _ == 0 else random.randrange(n)
            gt_path = self.paths[idx]["gt_path"]
            lq_path = self.paths[idx]["lq_path"]
            sample_type = self.paths[idx].get("sample_type", "unknown")
            last_pair = (gt_path, lq_path)

            img_bytes = self.file_client.get(gt_path, "gt")
            img_gt = imfrombytes(img_bytes, float32=True)
            img_bytes = self.file_client.get(lq_path, "lq")
            img_lq = imfrombytes(img_bytes, float32=True)

            if img_gt is not None and img_lq is not None:
                break
        else:
            raise RuntimeError(
                "Image decode failed (often corrupt PNG/CRC). Check or remove bad files. Last gt/lq:"
                f"\n  {last_pair[0]}\n  {last_pair[1]}"
            )

        if self.opt["phase"] == "train":
            gt_size = self.opt["gt_size"]
            img_gt, img_lq = padding(img_gt, img_lq, gt_size)
            img_gt, img_lq = paired_random_crop(
                img_gt, img_lq, gt_size, scale, gt_path
            )
            img_gt, img_lq = augment(
                [img_gt, img_lq], self.opt["use_hflip"], self.opt["use_rot"]
            )

        if self.opt.get("color") == "y":
            img_gt = bgr2ycbcr(img_gt, y_only=True)[..., None]
            img_lq = bgr2ycbcr(img_lq, y_only=True)[..., None]

        if self.opt["phase"] != "train":
            img_gt = img_gt[
                0 : img_lq.shape[0] * scale, 0 : img_lq.shape[1] * scale, :
            ]

        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        return {
            "lq": img_lq,
            "gt": img_gt,
            "lq_path": lq_path,
            "gt_path": gt_path,
            "sample_type": sample_type,
        }

    def __len__(self):
        return len(self.paths)
