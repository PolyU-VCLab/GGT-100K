import argparse
import logging
import os.path
import sys
import time
from collections import OrderedDict
import torchvision.utils as tvutils

import numpy as np
import torch
import torch.nn.functional as F
from IPython import embed
import lpips

import options as option
from models import create_model

sys.path.insert(0, "../../")
import open_clip
import utils as util
from data import create_dataloader, create_dataset
from data.util import bgr2ycbcr


def _sanitize_for_folder(name: str) -> str:
    safe = str(name).strip().replace("\\", "/").strip("/")
    safe = safe.replace("/", "_").replace(" ", "_")
    return safe or "unknown"


#### options
parser = argparse.ArgumentParser()
parser.add_argument("-opt", type=str, required=True, help="Path to options YMAL file.")
parser.add_argument(
    "--meta",
    type=str,
    default=None,
    help='JSONL manifest: each line {"lq":"abs_path","gt":"abs_path"}',
)
parser.add_argument(
    "--results-dir",
    type=str,
    default=None,
    help="Optional: override output directory",
)
args = parser.parse_args()
opt = option.parse(args.opt, is_train=False)

opt = option.dict_to_nonedict(opt)

# FoundIR-style meta (jsonl) input: switch dataset to MD_jsonl.
if args.meta is not None:
    if not os.path.isfile(args.meta):
        raise FileNotFoundError(f"meta file not found: {args.meta}")
    for _, dataset_opt in opt["datasets"].items():
        dataset_opt["mode"] = "MD_jsonl"
        dataset_opt["jsonl_path"] = args.meta
        dataset_opt.pop("dataroot_GT", None)
        dataset_opt.pop("dataroot_LQ", None)

if args.results_dir is not None:
    opt["path"]["results_root"] = args.results_dir
    opt["path"]["log"] = args.results_dir

#### mkdir and logger
util.mkdirs(
    (
        path
        for key, path in opt["path"].items()
        if not key == "experiments_root"
        and "pretrain_model" not in key
        and "resume" not in key
    )
)

os.system("rm ./result")
os.symlink(os.path.join(opt["path"]["results_root"], ".."), "./result")

util.setup_logger(
    "base",
    opt["path"]["log"],
    "test_" + opt["name"],
    level=logging.INFO,
    screen=True,
    tofile=True,
)
logger = logging.getLogger("base")
logger.info(option.dict2str(opt))

#### Create test dataset and dataloader
test_loaders = []
for phase, dataset_opt in sorted(opt["datasets"].items()):
    test_set = create_dataset(dataset_opt)
    test_loader = create_dataloader(test_set, dataset_opt)
    logger.info(
        "Number of test images in [{:s}]: {:d}".format(
            dataset_opt["name"], len(test_set)
        )
    )
    test_loaders.append(test_loader)

# load pretrained model by default
model = create_model(opt)
device = model.device

# clip_model, _preprocess = clip.load("ViT-B/32", device=device)
if opt['path']['daclip'] is not None:
    clip_model, preprocess = open_clip.create_model_from_pretrained('daclip_ViT-B-32', pretrained="/home/notebook/data/group/zjx/project/RealLQ/Baseline_training_code/daclip-uir/pretrained/daclip_ViT-B-32.pt")
else:
    clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
tokenizer = open_clip.get_tokenizer('ViT-B-32')
clip_model = clip_model.to(device)


sde = util.IRSDE(max_sigma=opt["sde"]["max_sigma"], T=opt["sde"]["T"], schedule=opt["sde"]["schedule"], eps=opt["sde"]["eps"], device=device)
sde.set_model(model.model)
lpips_fn = lpips.LPIPS(net='alex').to(device)

scale = opt['degradation']['scale']
sampling_mode = opt["sde"]["sampling_mode"]
# Inference-only save; metrics off by default.
compute_metrics = False

for test_loader in test_loaders:
    test_set_name = test_loader.dataset.opt["name"]  # path opt['']
    logger.info("\nTesting [{:s}]...".format(test_set_name))
    test_start_time = time.time()
    dataset_dir = os.path.join(opt["path"]["results_root"], test_set_name)
    util.mkdir(dataset_dir)

    test_results = OrderedDict()
    test_results["psnr"] = []
    test_results["ssim"] = []
    test_results["psnr_y"] = []
    test_results["ssim_y"] = []
    test_results["lpips"] = []
    test_times = []

    for i, test_data in enumerate(test_loader):
        if (i + 1) % 20 == 0 and test_times:
            avg_t = sum(test_times) / len(test_times)
            remaining = max(0, len(test_loader.dataset) - (i + 1))
            eta = remaining * avg_t
            logger.info(
                "speed: {:.3f}s/img; progress: {}/{}; ETA: {:.1f}min".format(
                    avg_t, i + 1, len(test_loader.dataset), eta / 60.0
                )
            )
        single_img_psnr = []
        single_img_ssim = []
        single_img_psnr_y = []
        single_img_ssim_y = []
        # MD_jsonl always has GT; LQ_path field may be absent.
        need_GT = compute_metrics and ("GT" in test_data) and ("GT_path" in test_data)
        gt_path_list = test_data.get("GT_path", None)
        lq_path_list = test_data.get("LQ_path", test_data.get("lq_path", None))
        img_path = None
        # Naming decoupled from metrics: prefer original path fields from the sample.
        if gt_path_list is not None:
            img_path = gt_path_list[0] if isinstance(gt_path_list, (list, tuple)) else gt_path_list
        elif lq_path_list is not None:
            img_path = lq_path_list[0] if isinstance(lq_path_list, (list, tuple)) else lq_path_list
        else:
            for k in ["path", "img_path", "filename", "name"]:
                v = test_data.get(k, None)
                if v is None:
                    continue
                img_path = v[0] if isinstance(v, (list, tuple)) else v
                break
        if isinstance(img_path, bytes):
            img_path = img_path.decode("utf-8", errors="ignore")
        if isinstance(img_path, str):
            img_name = os.path.splitext(os.path.basename(img_path))[0]
        else:
            img_name = f"img_{i:06d}"
        sample_type = test_data.get("type", ["unknown"])
        if isinstance(sample_type, (list, tuple)):
            sample_type = sample_type[0] if sample_type else "unknown"
        sample_type = _sanitize_for_folder(sample_type)

        #### input dataset_LQ
        LQ, GT = test_data["LQ"], test_data["GT"]
        GT_orig = GT
        LQ_orig_h, LQ_orig_w = LQ.shape[-2], LQ.shape[-1]
        resize_for_infer = False
        infer_h, infer_w = LQ_orig_h, LQ_orig_w
        long_edge = max(LQ_orig_h, LQ_orig_w)
        if long_edge > 1024:
            resize_for_infer = True
            resize_ratio = 1024.0 / float(long_edge)
            infer_h = max(1, int(round(LQ_orig_h * resize_ratio)))
            infer_w = max(1, int(round(LQ_orig_w * resize_ratio)))
            LQ = F.interpolate(LQ, size=(infer_h, infer_w), mode="bicubic", align_corners=False)
            GT = F.interpolate(GT, size=(infer_h, infer_w), mode="bicubic", align_corners=False)
        img4clip = test_data["LQ_clip"].to(device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            image_context, degra_context = clip_model.encode_image(img4clip, control=True)
            image_context = image_context.float()
            degra_context = degra_context.float()

        noisy_state = sde.noise_state(LQ)

        model.feed_data(noisy_state, LQ, GT, text_context=degra_context, image_context=image_context)
        tic = time.time()
        model.test(sde, mode=sampling_mode, save_states=False)
        toc = time.time()
        test_times.append(toc - tic)

        visuals = model.get_current_visuals()
        SR_img = visuals["Output"]
        if resize_for_infer:
            sr_is_3d = SR_img.dim() == 3
            if sr_is_3d:
                SR_img = SR_img.unsqueeze(0)
            SR_img = F.interpolate(
                SR_img, size=(LQ_orig_h, LQ_orig_w), mode="bicubic", align_corners=False
            )
            if sr_is_3d:
                SR_img = SR_img.squeeze(0)
        output = util.tensor2img(SR_img.squeeze())  # uint8
        LQ_ = util.tensor2img(test_data["LQ"].squeeze())  # uint8
        GT_ = util.tensor2img(GT_orig.squeeze())  # uint8
        
        suffix = opt["suffix"]
        type_dir = os.path.join(dataset_dir, sample_type)
        util.mkdir(type_dir)
        if suffix:
            save_img_path = os.path.join(type_dir, img_name + suffix + ".png")
        else:
            save_img_path = os.path.join(type_dir, img_name + ".png")
        util.save_img(output, save_img_path)

        # remove it if you only want to save output images
        # LQ_img_path = os.path.join(dataset_dir, img_name + "_LQ.png")
        # GT_img_path = os.path.join(dataset_dir, img_name + "_HQ.png")
        # util.save_img(LQ_, LQ_img_path)
        # util.save_img(GT_, GT_img_path)

        if need_GT:
            gt_img = GT_ / 255.0
            sr_img = output / 255.0

            crop_border = opt["crop_border"] if opt["crop_border"] else scale
            if crop_border == 0:
                cropped_sr_img = sr_img
                cropped_gt_img = gt_img
            else:
                cropped_sr_img = sr_img[
                    crop_border:-crop_border, crop_border:-crop_border
                ]
                cropped_gt_img = gt_img[
                    crop_border:-crop_border, crop_border:-crop_border
                ]

            psnr = util.calculate_psnr(cropped_sr_img * 255, cropped_gt_img * 255)
            ssim = util.calculate_ssim(cropped_sr_img * 255, cropped_gt_img * 255)
            lp_score = lpips_fn(
                GT_orig.to(device) * 2 - 1, SR_img.to(device) * 2 - 1).squeeze().item()

            test_results["psnr"].append(psnr)
            test_results["ssim"].append(ssim)
            test_results["lpips"].append(lp_score)

            if len(gt_img.shape) == 3:
                if gt_img.shape[2] == 3:  # RGB image
                    sr_img_y = bgr2ycbcr(sr_img, only_y=True)
                    gt_img_y = bgr2ycbcr(gt_img, only_y=True)
                    if crop_border == 0:
                        cropped_sr_img_y = sr_img_y
                        cropped_gt_img_y = gt_img_y
                    else:
                        cropped_sr_img_y = sr_img_y[
                            crop_border:-crop_border, crop_border:-crop_border
                        ]
                        cropped_gt_img_y = gt_img_y[
                            crop_border:-crop_border, crop_border:-crop_border
                        ]
                    psnr_y = util.calculate_psnr(
                        cropped_sr_img_y * 255, cropped_gt_img_y * 255
                    )
                    ssim_y = util.calculate_ssim(
                        cropped_sr_img_y * 255, cropped_gt_img_y * 255
                    )

                    test_results["psnr_y"].append(psnr_y)
                    test_results["ssim_y"].append(ssim_y)

                    logger.info(
                        "img{:3d}:{:15s} - PSNR: {:.6f} dB; SSIM: {:.6f}; LPIPS: {:.6f}; PSNR_Y: {:.6f} dB; SSIM_Y: {:.6f}.".format(
                            i, img_name, psnr, ssim, lp_score, psnr_y, ssim_y
                        )
                    )
            else:
                logger.info(
                    "img:{:15s} - PSNR: {:.6f} dB; SSIM: {:.6f}.".format(
                        img_name, psnr, ssim
                    )
                )

                test_results["psnr_y"].append(psnr)
                test_results["ssim_y"].append(ssim)
        else:
            logger.info(img_name)


    if compute_metrics and test_results["psnr"] and test_results["ssim"]:
        ave_lpips = sum(test_results["lpips"]) / len(test_results["lpips"])
        ave_psnr = sum(test_results["psnr"]) / len(test_results["psnr"])
        ave_ssim = sum(test_results["ssim"]) / len(test_results["ssim"])
        logger.info(
            "----Average PSNR/SSIM results for {}----\n\tPSNR: {:.6f} dB; SSIM: {:.6f}\n".format(
                test_set_name, ave_psnr, ave_ssim
            )
        )
        if test_results["psnr_y"] and test_results["ssim_y"]:
            ave_psnr_y = sum(test_results["psnr_y"]) / len(test_results["psnr_y"])
            ave_ssim_y = sum(test_results["ssim_y"]) / len(test_results["ssim_y"])
            logger.info(
                "----Y channel, average PSNR/SSIM----\n\tPSNR_Y: {:.6f} dB; SSIM_Y: {:.6f}\n".format(
                    ave_psnr_y, ave_ssim_y
                )
            )
        logger.info("----average LPIPS\t: {:.6f}\n".format(ave_lpips))
    else:
        logger.info("Metrics are skipped (compute_metrics=False).")

    print(f"average test time: {np.mean(test_times):.4f}")
