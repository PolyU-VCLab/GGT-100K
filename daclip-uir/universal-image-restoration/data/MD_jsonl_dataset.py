import json
import random
import sys

from PIL import Image
import cv2
import numpy as np
import torch
import torch.utils.data as data
from torchvision.transforms import (
    CenterCrop,
    Compose,
    InterpolationMode,
    Normalize,
    Resize,
    ToTensor,
)

try:
    sys.path.append("..")
    import data.util as util
except ImportError:
    pass


def clip_transform(np_image, resolution=224):
    pil_image = Image.fromarray((np_image * 255).astype(np.uint8))
    return Compose(
        [
            Resize(resolution, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(resolution),
            ToTensor(),
            Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )(pil_image)


class MDJsonlDataset(data.Dataset):
    """
    Read paired LQ/GT image paths from a jsonl file.
    Each line should be a JSON object with keys: {"lq": "...", "gt": "..."}.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.size = opt.get("patch_size", 256)
        self.default_type = opt.get("default_type", "mixed")
        self.samples = []

        jsonl_path = opt.get("jsonl_path", None)
        assert jsonl_path is not None, "jsonl_path is required for MD_jsonl mode."

        with open(jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                lq_path = item.get("lq", None)
                gt_path = item.get("gt", None)
                sample_type = item.get("type", self.default_type)
                if lq_path is None or gt_path is None:
                    continue
                self.samples.append((lq_path, gt_path, sample_type))

        assert len(self.samples) > 0, "No valid lq/gt pairs found in jsonl_path."

    def __getitem__(self, index):
        lq_path, gt_path, sample_type = self.samples[index]

        img_GT = util.read_img(None, gt_path, None)
        img_LQ = util.read_img(None, lq_path, None)

        if self.opt["phase"] == "train":
            # If short side < patch_size, upscale so short side equals patch_size, then crop
            # GT/LQ share the same scale to stay aligned
            h_gt, w_gt, _ = img_GT.shape
            h_lq, w_lq, _ = img_LQ.shape
            short_gt = min(h_gt, w_gt)
            short_lq = min(h_lq, w_lq)
            if min(short_gt, short_lq) < self.size:
                scale = max(self.size / float(short_gt), self.size / float(short_lq))
                new_w_gt = max(self.size, int(round(w_gt * scale)))
                new_h_gt = max(self.size, int(round(h_gt * scale)))
                new_w_lq = max(self.size, int(round(w_lq * scale)))
                new_h_lq = max(self.size, int(round(h_lq * scale)))
                img_GT = cv2.resize(img_GT, (new_w_gt, new_h_gt), interpolation=cv2.INTER_CUBIC)
                img_LQ = cv2.resize(img_LQ, (new_w_lq, new_h_lq), interpolation=cv2.INTER_CUBIC)

            H, W, _ = img_GT.shape
            rnd_h = random.randint(0, max(0, H - self.size))
            rnd_w = random.randint(0, max(0, W - self.size))
            img_GT = img_GT[rnd_h : rnd_h + self.size, rnd_w : rnd_w + self.size, :]
            img_LQ = img_LQ[rnd_h : rnd_h + self.size, rnd_w : rnd_w + self.size, :]

            img_LQ, img_GT = util.augment(
                [img_LQ, img_GT],
                self.opt["use_flip"],
                self.opt["use_rot"],
                mode=self.opt["mode"],
            )

        if self.opt["color"]:
            img_GT = util.channel_convert(img_GT.shape[2], self.opt["color"], [img_GT])[0]
            img_LQ = util.channel_convert(img_LQ.shape[2], self.opt["color"], [img_LQ])[0]

        if img_GT.shape[2] == 3:
            img_GT = img_GT[:, :, [2, 1, 0]]
            img_LQ = img_LQ[:, :, [2, 1, 0]]

        lq4clip = clip_transform(img_LQ)

        img_GT = torch.from_numpy(
            np.ascontiguousarray(np.transpose(img_GT, (2, 0, 1)))
        ).float()
        img_LQ = torch.from_numpy(
            np.ascontiguousarray(np.transpose(img_LQ, (2, 0, 1)))
        ).float()

        return {
            "GT": img_GT,
            "LQ": img_LQ,
            "LQ_clip": lq4clip,
            "type": sample_type,
            "GT_path": gt_path,
        }

    def __len__(self):
        return len(self.samples)
