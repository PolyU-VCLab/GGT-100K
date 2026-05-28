import torch
from torch.nn import functional as F

import os.path as osp
from tqdm import tqdm

from basicsr.metrics import calculate_metric
from basicsr.models.sr_model import SRModel
from basicsr.utils import imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY


def _sanitize_for_folder(name):
    safe = str(name).strip().replace("\\", "/").strip("/")
    safe = safe.replace("/", "_").replace(" ", "_")
    return safe or "unknown"


@MODEL_REGISTRY.register()
class MambaIRv2Model(SRModel):
    """MambaIRv2 model for image restoration."""

    # test by partitioning
    def test(self):
        _, c, h, w = self.lq.size()
        split_token_h = h // 200 + 1  # number of horizontal cut sections
        split_token_w = w // 200 + 1  # number of vertical cut sections
        # padding
        mod_pad_h, mod_pad_w = 0, 0
        if h % split_token_h != 0:
            mod_pad_h = split_token_h - h % split_token_h
        if w % split_token_w != 0:
            mod_pad_w = split_token_w - w % split_token_w
        img = F.pad(self.lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        _, _, h_pad, w_pad = img.size()
        split_h = h_pad // split_token_h  # height of each partition
        split_w = w_pad // split_token_w  # width of each partition
        # overlapping
        shave_h = split_h // 10
        shave_w = split_w // 10
        scale = self.opt.get('scale', 1)
        rows = h_pad // split_h
        cols = w_pad // split_w
        slices = []  # list of partition borders
        for i in range(rows):
            for j in range(cols):
                if i == 0 and i == rows - 1:
                    top = slice(i * split_h, (i + 1) * split_h)
                elif i == 0:
                    top = slice(i * split_h, (i + 1) * split_h + shave_h)
                elif i == rows - 1:
                    top = slice(i * split_h - shave_h, (i + 1) * split_h)
                else:
                    top = slice(i * split_h - shave_h, (i + 1) * split_h + shave_h)

                if j == 0 and j == cols - 1:
                    left = slice(j * split_w, (j + 1) * split_w)
                elif j == 0:
                    left = slice(j * split_w, (j + 1) * split_w + shave_w)
                elif j == cols - 1:
                    left = slice(j * split_w - shave_w, (j + 1) * split_w)
                else:
                    left = slice(j * split_w - shave_w, (j + 1) * split_w + shave_w)
                slices.append((top, left))

        img_chops = []
        for top, left in slices:
            img_chops.append(img[..., top, left])

        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                outputs = [self.net_g_ema(chop) for chop in img_chops]
                output = torch.zeros(1, c, h_pad * scale, w_pad * scale, device=img.device, dtype=img.dtype)
                for i in range(rows):
                    for j in range(cols):
                        top = slice(i * split_h * scale, (i + 1) * split_h * scale)
                        left = slice(j * split_w * scale, (j + 1) * split_w * scale)
                        if i == 0:
                            top_local = slice(0, split_h * scale)
                        else:
                            top_local = slice(shave_h * scale, (shave_h + split_h) * scale)
                        if j == 0:
                            left_local = slice(0, split_w * scale)
                        else:
                            left_local = slice(shave_w * scale, (shave_w + split_w) * scale)
                        output[..., top, left] = outputs[i * cols + j][..., top_local, left_local]
                self.output = output
        else:
            self.net_g.eval()
            with torch.no_grad():
                outputs = [self.net_g(chop) for chop in img_chops]
                output = torch.zeros(1, c, h_pad * scale, w_pad * scale, device=img.device, dtype=img.dtype)
                for i in range(rows):
                    for j in range(cols):
                        top = slice(i * split_h * scale, (i + 1) * split_h * scale)
                        left = slice(j * split_w * scale, (j + 1) * split_w * scale)
                        if i == 0:
                            top_local = slice(0, split_h * scale)
                        else:
                            top_local = slice(shave_h * scale, (shave_h + split_h) * scale)
                        if j == 0:
                            left_local = slice(0, split_w * scale)
                        else:
                            left_local = slice(shave_w * scale, (shave_w + split_w) * scale)
                        output[..., top, left] = outputs[i * cols + j][..., top_local, left_local]
                self.output = output
            self.net_g.train()

        _, _, out_h, out_w = self.output.size()
        self.output = self.output[:, :, 0:out_h - mod_pad_h * scale, 0:out_w - mod_pad_w * scale]

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)

        if with_metrics:
            if not hasattr(self, 'metric_results'):
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            self._initialize_best_metric_results(dataset_name)
            self.metric_results = {metric: 0 for metric in self.metric_results}

        metric_data = dict()
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit='image')

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            sample_type = val_data.get('sample_type', ['unknown'])
            if isinstance(sample_type, (list, tuple)):
                sample_type = sample_type[0] if sample_type else 'unknown'
            sample_type = _sanitize_for_folder(sample_type)

            self.feed_data(val_data)
            self.test()

            visuals = self.get_current_visuals()
            sr_img = tensor2img([visuals['result']])
            metric_data['img'] = sr_img
            if 'gt' in visuals:
                gt_img = tensor2img([visuals['gt']])
                metric_data['img2'] = gt_img
                del self.gt

            del self.lq
            del self.output
            torch.cuda.empty_cache()

            if save_img:
                if self.opt['is_train']:
                    save_img_path = osp.join(
                        self.opt['path']['visualization'], img_name, f'{img_name}_{current_iter}.png'
                    )
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'],
                            dataset_name,
                            sample_type,
                            f'{img_name}_{self.opt["val"]["suffix"]}.png',
                        )
                    else:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'],
                            dataset_name,
                            sample_type,
                            f'{img_name}_{self.opt["name"]}.png',
                        )
                imwrite(sr_img, save_img_path)

            if with_metrics:
                for name, opt_ in self.opt['val']['metrics'].items():
                    self.metric_results[name] += calculate_metric(metric_data, opt_)

            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')

        if use_pbar:
            pbar.close()

        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= (idx + 1)
                self._update_best_metric_result(dataset_name, metric, self.metric_results[metric], current_iter)
            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

