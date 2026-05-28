import torch
from torch.nn import functional as F
import os.path as osp
from tqdm import tqdm

from basicsr.metrics import calculate_metric
from basicsr.utils import imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.models.sr_model import SRModel
import math


def _sanitize_for_folder(name):
    safe = str(name).strip().replace("\\", "/").strip("/")
    safe = safe.replace("/", "_").replace(" ", "_")
    return safe or "unknown"


@MODEL_REGISTRY.register()
class UformerModel(SRModel):
    def test(self):
        scale = self.opt.get('scale', 1)
        factor = 128
        original = self.lq
        rgb_noisy, mask = self.expand2square(self.lq, factor, scale)
        img = rgb_noisy
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self.net_g_ema(img)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.output = self.net_g(img)
            self.net_g.train()
        self.output = torch.masked_select(self.output, mask.bool()).reshape(1,3,original.shape[2]*scale,original.shape[3]*scale)
    def expand2square(self, timg, factor,scale):
        _, _, h, w = timg.size()

        X = int(math.ceil(max(h, w) / float(factor)) * factor)

        img = torch.zeros(1, 3, X, X).type_as(timg).to(self.device) # 3, h,w
        mask = torch.zeros(1, 1, X*scale, X*scale).type_as(timg).to(self.device)

        # print(img.size(),mask.size())
        # print((X - h)//2, (X - h)//2+h, (X - w)//2, (X - w)//2+w)
        img[:, :, ((X - h) // 2):((X - h) // 2 + h), ((X - w) // 2):((X - w) // 2 + w)] = timg
        mask[:, :, ((X - h)*scale // 2):((X - h)*scale // 2 + h*scale), ((X - w)*scale // 2):((X - w)*scale // 2 + w*scale)].fill_(1)

        return img, mask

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
