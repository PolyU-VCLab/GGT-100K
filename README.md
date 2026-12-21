<div align="center">

<!-- TODO: Optional logo -->
<!-- <p align="center">
  <img src="docs/static/images/logo.png" alt="GGT-100K logo" width="72%">
</p> -->

# GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration

<p align="center"><i>Real-world LQ–HQ pairs from MFMs to expand IR generalization boundaries.</i></p>


[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b.svg)](https://arxiv.org/abs/2605.31039)
[![GGT-100K-HuggingFace](https://img.shields.io/badge/GGT--100K-HuggingFace-FCC624.svg)](https://huggingface.co/datasets/VCLab-PolyU/GGT-100K)
[![GGT-100K-BaiduDisk](https://img.shields.io/badge/GGT--100K-BaiduDisk-0EA5E9.svg)](https://pan.baidu.com/s/1d-wly8RDoCOi59kBL5reSQ?pwd=f38z)
[![ProjectPage](https://img.shields.io/badge/Project-Page-8F1329.svg)](https://polyu-vclab.github.io/GGT-100K/)


[Xiangtao Kong](https://scholar.google.com/citations?user=lueNzSgAAAAJ&hl=zh-CN)<sup>1,2,&#42;</sup> |
[Jixin Zhao](https://scholar.google.com/citations?user=0Z89rfUAAAAJ)<sup>1,2,&#42;</sup> |
[Lingchen Sun](https://scholar.google.com/citations?user=ZCDjTn8AAAAJ&hl=zh-CN)<sup>1,2;</sup> |
[Rongyuan Wu](https://scholar.google.com/citations?user=A-U8zE8AAAAJ&hl=zh-CN)<sup>1,2;</sup> |
[Lei Zhang](https://www4.comp.polyu.edu.hk/~cslzhang/)<sup>1,2,&dagger;</sup>

<sup>1</sup> The Hong Kong Polytechnic University  
<sup>2</sup> OPPO Research Institute

<sup>&#42;</sup> Equal contribution. <sup>&dagger;</sup> Corresponding author.

</div>

<!-- Optional teaser image -->
<!-- ![teaser](docs/static/images/teaser.png) -->


<a id="news"></a>
## &#x1F4F0; News

- **2026-12-16**: Accepted by ICLR 2027.
- **2026-06-01**: Released the [paper](https://arxiv.org/abs/2605.31039).
- **2026-05-28**: Released the [GGT-100K dataset](https://huggingface.co/datasets/VCLab-PolyU/GGT-100K), baseline training code, and checkpoints.
---


https://github.com/user-attachments/assets/010c7022-1dfd-4370-8f5c-e212d2c01fad
<p align="center"><b>Demo.</b> Comparing the LQ-GT pairs from GGT-100K. (You can slide it on the <a href="https://polyu-vclab.github.io/GGT-100K" target="_blank">Project Page</a>).</p>

<p align="center">
  <img src="docs/static/images/overview.png" alt="GGT-100K overview" width="100%">
</p>
<p align="center"><em>Overview of GGT-100K.</em></p>

<p align="center">
  <img src="docs/static/images/compare1.png" alt="GGT-100K compare1" width="100%">
</p>
<p align="center"><em> GGT-100K significantly improves the generalization capability of the models to real-world degradations. </em></p>


## &#x1F4CC; Quick Links

- [&#x1F4F0; News](#news)
- [&#x1F9F0; Download GGT-100K Dataset](#dataset)
- [&#x1F3D7;&#xFE0F; Construction Process of GGT-100K (including Restoration Evaluation of SOTA MFMs)](#construction)
- [&#x1F5BC;&#xFE0F; Experimental Results](#exps)
- [&#x1F3CB;&#xFE0F; Baseline Models Training](#training)
- [&#x1F50D; Baseline Models Inference](#inference)
- [&#x1F4EE; Contact](#contact)
- [&#x1F4DA; Citation](#citation)


---

<!-- TODO: Optional figures / qualitative results -->
<!--
<p align="center">
  <img src="docs/static/images/qualitative.jpg" alt="GGT-100K qualitative results" width="100%">
</p>
<p align="center"><em>Qualitative results on GGT-100K.</em></p>
-->

<a id="dataset"></a>
## &#x1F9F0; Download GGT-100K Dataset

### Download links

- **[Hugging Face](https://huggingface.co/datasets/VCLab-PolyU/GGT-100K/tree/main)**
- **[Baidu Disk](https://pan.baidu.com/s/1d-wly8RDoCOi59kBL5reSQ?pwd=f38z)** (password: `f38z`)


### Expected file structure

The download links contain **three parts**:

- **`GGT-100K`**: the main paired dataset.
- **`existing-dataset`**: external/previous datasets used in our paper. We recommend downloading and using it **together** with GGT-100K for training.
- **`pretrained-models`**: pretrained checkpoints for baseline models, including **10 models × 2 settings** (**20 checkpoints** in total): trained on **existing data only** vs. trained on **existing data + GGT-100K**.

We provide **three JSONL files** that list paired paths using **relative file paths** (relative to the dataset root), for convenient baseline usage:

- **Train (existing data, without GGT-100K)**: `train_existing.jsonl`
- **Train (existing data + GGT-100K)**: `train_existing_GGT.jsonl`
- **Test (GGT-100K-500)**: `test_GGT_500.jsonl`

Each line is a pair:

```json
{"gt":"relative/path/to/GT.png","lq":"relative/path/to/LQ.png","prompt":""}
```

**Note**: Among the baseline methods in this project, **only Qwen-Image-Edit (`qwen-image-edit`) uses the `prompt` field**. For other methods, `prompt` can be left empty.

When using these lists, you should join the relative paths with your local dataset root directory.


### License

This dataset is released under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** license: [License text](https://creativecommons.org/licenses/by-nc-nd/4.0/)

---

<a id="construction"></a>
## &#x1F3D7;&#xFE0F; Construction Process of GGT-100K

<details>
<summary><strong>Click to expand construction details</strong></summary>

<br>

<p align="center">
  <img src="docs/static/images/collect.png" alt="GGT-100K construction overview" width="100%" loading="lazy">
</p>
<p align="center"><em>GGT-100K is constructed by these four steps.</em></p>

### Restoration evaluation of MFMs

We evaluate existing MFMs and report the quantitative results below.

<p align="center">
  <img src="docs/static/images/table1.png" alt="MFM restoration evaluation table" width="100%" loading="lazy">
</p>

</details>

---


<a id="exps"></a>
## &#x1F5BC;&#xFE0F; Experimental Results

<details>
<summary><strong>Click to expand experimental results</strong></summary>

<br>

To demonstrate the effectiveness of GGT-100K, we train **10 restoration models** with and without GGT-100K, and report quantitative and visual results.

### Quantitative comparison

<p align="center">
  <img src="docs/static/images/table2.png" alt="Experimental results table" width="100%" loading="lazy">
</p>

### Visual comparison

<p align="center">
  <img src="docs/static/images/visual_main.png" alt="Visual comparison (main)" width="100%" loading="lazy">
</p>

<p align="center">
  <img src="docs/static/images/visual2.png" alt="Visual comparison (more)" width="100%" loading="lazy">
</p>

</details>

---

<a id="training"></a>
## &#x1F3CB;&#xFE0F; Training


### Baseline Methods Training

The codes we use are all official open-source codes. The configurations for each environment can be referred to in the source project.

We also provide a **minimal baseline training launcher** for the following methods under `GGT-100K/`:

- **DA-CLIP UIR** (`daclip-uir`)
- **FoundIR** (`FoundIR`)
- **MoCE-IR** (`MoCE-IR`)
- **BasicSR family** (`X-Restormer`): XRestormer / NAFNet / PromptIR / MPRNet / SwinIR
- **Qwen-Image-Edit** (`qwen-image-edit`)
- **Flux-ControlNet** (`flux-controlnet`)

All baseline commands are unified in `train.sh` and can be configured via JSONL paths:

- `--train-jsonl`: training pairs JSONL (each line: `{"gt":"...","lq":"...","prompt":"..."}`; absolute paths recommended)
  - **Note**: **only Qwen-Image-Edit (`qwen-image-edit`) uses `prompt`**. For other methods, `prompt` can be empty.

Examples:

```bash
cd GGT-100K

# (1) Train WITHOUT GGT-100K (existing data only)
bash train.sh --method swinir \
  --train-jsonl train_existing.jsonl

# (2) Train WITH GGT-100K (existing + GGT-100K)
bash train.sh --method swinir \
  --train-jsonl train_existing_GGT.jsonl

# FoundIR (supports --meta as JSONL)
bash train.sh --method foundir \
  --train-jsonl train_existing_GGT.jsonl

# MoCE-IR (paired training via --trainset paired_meta)
bash train.sh --method moce-ir \
  --train-jsonl train_existing_GGT.jsonl \
  --model MoCE_IR_S --epochs 120

# Qwen-Image-Edit (LoRA finetune; requires full Qwen-Image-Edit-2511 base weights + torchrun)
# train.sh auto-detects weights under qwen-image-edit/Qwen-Image-Edit-2511 or ../Edit_model/Qwen/Qwen-Image-Edit-2511
bash train.sh --method qwen-image-edit \
  --train-jsonl train_existing_GGT.jsonl \
  --workdir ./outputs_qwenir
  --qwen-pretrained-model ../model/Qwen-Image-Edit-2511

# Flux-ControlNet (uses script defaults; override via extra args if needed)
bash train.sh --method flux-controlnet \
  --train-jsonl train_existing_GGT.jsonl \
  --workdir ./outputs_flux_controlnet
```

---

<a id="inference"></a>
## &#x1F50D; Inference

All baseline inference commands are unified in `test.sh`. Please first download the pretrained model by:
- **[Hugging Face](https://huggingface.co/datasets/VCLab-PolyU/GGT-100K/tree/main)**
- **[Baidu Disk](https://pan.baidu.com/s/1d-wly8RDoCOi59kBL5reSQ?pwd=f38z)** (password: `f38z`)


Common arguments:

- `--test-jsonl`: paired test JSONL (each line: `{"gt":"...","lq":"...","prompt":"..."}`; absolute paths recommended)
  - **Note**: **only Qwen-Image-Edit (`qwen-image-edit`) uses `prompt`**. For other methods, `prompt` can be empty.
- `--ckpt`: checkpoint path (format depends on method: `.pth` / `.pt` / `.ckpt` / `Folder`)
- `--results-dir`: output directory for saving results (recommended to always set)

Examples:

```bash
cd GGT-100K

# BasicSR family (SwinIR)
bash test.sh --method swinir \
  --test-jsonl test_GGT_500.jsonl \
  --ckpt GGT-100K-preatrained/model/SwinIR.pth \
  --results-dir abs_path/results_swinir

# FoundIR
bash test.sh --method foundir \
  --test-jsonl test_GGT_500.jsonl \
  --ckpt GGT-100K-preatrained/model/model-2000.pt \
  --results-dir abs_path/results_foundir

# MoCE-IR (paired JSONL testing)
bash test.sh --method moce-ir \
  --ckpt GGT-100K-preatrained/model/last.ckpt \
  --model MoCE_IR_S \
  --benchmarks paired_jsonl \
  --meta test_GGT_500.jsonl \
  --save_results \
  --results-dir abs_path/results_moceir

# Qwen-Image-Edit (inference needs base model dir + LoRA weights)
bash test.sh --method qwen-image-edit \
  --test-jsonl test_GGT_500.jsonl \
  --ckpt GGT-100K-preatrained/model/pytorch_lora_weights.safetensors \
  --base-model ../model/Qwen-Image-Edit-2511 \
  --results-dir abs_path/results_qwenir

# Flux-ControlNet (inference needs base FLUX model dir + ControlNet checkpoint)
bash test.sh --method flux-controlnet \
  --test-jsonl test_GGT_500.jsonl \
  --ckpt GGT-100K-preatrained/model/checkpoint-200001 \
  --flux-pretrained-model ../model/FLUX.1-dev \
  --results-dir abs_path/results_flux_controlnet
```

---

<a id="contact"></a>
## &#x1F4EE; Contact

If you have any questions, please feel free to contact: `xiangtao.kong@connect.polyu.hk`

<a id="citation"></a>
## &#x1F4DA; Citation

```
@article{kong2026GGT-100K,
  title={GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration},
  author={Kong, Xiangtao and Zhao, Jixin and Sun, Lingchen and Wu, Rongyuan and Zhang, Lei},
  journal={arXiv preprint arXiv:2605.31039},
  year={2026}
}
```



