<div align="center">

<!-- TODO: Optional logo -->
<!-- <p align="center">
  <img src="assets/logo.png" alt="GGT-100K logo" width="72%">
</p> -->

# GGT-100K: Generative Ground Truth for Generalizable Real-World Image Restoration

<p align="center"><i>A real paired dataset to expand the generalization boundaries of real-world image restoration models.</i></p>


[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b.svg)]()
[![GGT-100K-HuggingFace](https://img.shields.io/badge/GGT--100K-HuggingFace-FCC624.svg)](https://huggingface.co/datasets/VCLab-PolyU/GGT-100K/tree/main)
[![GGT-100K-BaiduDisk](https://img.shields.io/badge/GGT--100K-BaiduDisk-0EA5E9.svg)](https://pan.baidu.com/s/1d-wly8RDoCOi59kBL5reSQ?pwd=f38z (password: f38z))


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
<!-- ![teaser](assets/teaser.png) -->

<p align="center">
  <img src="assets/overview.png" alt="GGT-100K overview" width="100%">
</p>
<p align="center"><em>Overview of GGT-100K.</em></p>

<p align="center">
  <img src="assets/compare1.png" alt="GGT-100K comapre1" width="100%">
</p>
<p align="center"><em> GGT-100K significantly improves the generalization capability of the models to real-world degradations. </em></p>


## &#x1F4CC; Quick Links

- [&#x1F4F0; News](#news)
- [&#x1F9F0; Download GGT-100K Dataset](#dataset)
- [&#x1F9F0; Construction Process of GGT-100K](#construction)
- [&#x1F3CB;&#xFE0F; Baseline Training](#training)
- [&#x1F50D; Inference](#inference)
- [&#x1F5BC;&#xFE0F; Experimental Results](#exps)
- [&#x1F4EE; Contact](#contact)
- [&#x1F4DA; Citation](#citation)

<a id="news"></a>
## &#x1F4F0; News

**TODO**: Add release notes.

---

<!-- TODO: Optional figures / qualitative results -->
<!--
<p align="center">
  <img src="assets/qualitative.jpg" alt="GGT-100K qualitative results" width="100%">
</p>
<p align="center"><em>Qualitative results on GGT-100K.</em></p>
-->

<a id="dataset"></a>
## &#x1F9F0; Download GGT-100K Dataset

### Download links

- **Hugging Face**: `https://huggingface.co/datasets/VCLab-PolyU/GGT-100K/tree/main`
- **Baidu Disk**: `https://pan.baidu.com/s/1d-wly8RDoCOi59kBL5reSQ?pwd=f38z` (password: `f38z`)


### Expected file structure

The links contain **two parts**:

- **`GGT-100K`**: the main paired dataset.
- **`existing-dataset`**: external/previous datasets used in our paper. We recommend downloading and using it **together** with GGT-100K for training.

We also provide **two JSONL files** that list paired paths using **relative file paths** (relative to the dataset root), for convenient baseline usage:

We provide **three JSONL files** for training and testing:

- **Train (existing data, without GGT-100K)**: `train_existing.jsonl`
- **Train (existing data + GGT-100K)**: `train_existing_GGT.jsonl`
- **Test (GGT-100K-500)**: `test_GGT_500.jsonl`

Each line is a pair:

```json
{"gt":"relative/path/to/GT.png","lq":"relative/path/to/LQ.png","prompt":""}
```

When using these lists, you should join the relative paths with your local dataset root directory.


### License / Terms

This dataset is released under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** license:

License text: `https://creativecommons.org/licenses/by-nc-nd/4.0/`

---

<a id="construction"></a>
## &#x1F9F0; Construction Process of GGT-100K

GGT-100K is constructed by: **data collection → evaluation of existing MFMs → filtering → quality control**.

<p align="center">
  <img src="assets/collect.png" alt="GGT-100K construction overview" width="100%">
</p>

### Restoration evaluation of MFMs

We evaluate existing MFMs and report the quantitative results below.

<p align="center">
  <img src="assets/table1.png" alt="MFM restoration evaluation table" width="100%">
</p>

---

<a id="MFMs"></a>
## &#x1F4CA; Restoration Evaluation of MFMs (GPT-Image-2, NanoBanana-2, etc.)

We report restoration evaluation results of existing **multimodal foundation models (MFMs)** on real world low quality images.

**TODO**: Add the evaluation table/figures and the exact experimental setup (prompting, resolution, metrics, and test split).

---

<a id="exps"></a>
## &#x1F5BC;&#xFE0F; Experimental Results

We compare each baseline **with** and **without** training on GGT-100K.

### Quantitative comparison

<p align="center">
  <img src="assets/table2.png" alt="Experimental results table" width="100%">
</p>

### Visual comparison

<p align="center">
  <img src="assets/visual_main.png" alt="Visual comparison (main)" width="100%">
</p>

<p align="center">
  <img src="assets/visual2.png" alt="Visual comparison (more)" width="100%">
</p>

---

<a id="training"></a>
## &#x1F3CB;&#xFE0F; Training


### Baseline Methods Training

We also provide a **minimal baseline training launcher** for the following methods under `GGT-100K/`:

- **DA-CLIP UIR** (`daclip-uir`)
- **FoundIR** (`FoundIR`)
- **MoCE-IR** (`MoCE-IR`)
- **BasicSR family** (`X-Restormer`): XRestormer / NAFNet / PromptIR / MPRNet / SwinIR
- **QwenIR** (`qwenir`)
- **Flux-ControlNet** (`flux-controlnet`)

All baseline commands are unified in `train.sh` and can be configured via JSONL paths:

- `--train-jsonl`: training pairs JSONL (each line: `{"gt":"...","lq":"..."，"prompt":"..."}`; absolute paths recommended)

Examples:

```bash
cd GGT-100K

# (1) Train WITHOUT GGT-100K (existing data only)
bash train.sh --method swinir \
  --train-jsonl train_existing_data.jsonl \
  --gpus 0

# (2) Train WITH GGT-100K (existing + GGT-100K)
bash train.sh --method swinir \
  --train-jsonl train_existing_GGT.jsonl \
  --gpus 0

# FoundIR (supports --meta as JSONL)
bash train.sh --method foundir \
  --train-jsonl train_existing_GGT.jsonl \
  --gpus 0

# MoCE-IR (paired training via --trainset paired_meta)
bash train.sh --method moce-ir \
  --train-jsonl train_existing_GGT.jsonl \
  --gpus 0 \
  --model MoCE_IR_S --epochs 120 --num_gpus 1

# QwenIR (LoRA finetune; requires torchrun; output_dir controlled by --workdir)
bash train.sh --method qwenir \
  --train-jsonl train_existing_GGT.jsonl \
  --gpus 0 \
  --workdir ./outputs_qwenir

# Flux-ControlNet (requires base FLUX model path)
bash train.sh --method flux-controlnet \
  --train-jsonl train_existing_GGT.jsonl \
  --gpus 0 \
  --flux-pretrained-model /abs/path/to/FLUX.1-dev \
  --workdir ./outputs_flux_controlnet
```

---

<a id="inference"></a>
## &#x1F50D; Inference

All baseline inference commands are unified in `test.sh`.

Common arguments:

- `--test-jsonl`: paired test JSONL (each line: `{"gt":"...","lq":"..."},"prompt":"..."`; absolute paths recommended)
- `--ckpt`: checkpoint path (format depends on method: `.pth` / `.pt` / `.ckpt`)
- `--results-dir`: output directory (optional)

Examples:

```bash
cd GGT-100K

# BasicSR family (SwinIR)
bash test.sh --method swinir \
  --test-jsonl test_GGT_500.jsonl \
  --ckpt /abs/path/to/SwinIR.pth \
  --gpus 0

# FoundIR
bash test.sh --method foundir \
  --test-jsonl test_GGT_500.jsonl \
  --ckpt /abs/path/to/model-2000.pt \
  --results-dir ./results_foundir

# MoCE-IR (paired JSONL testing)
bash test.sh --method moce-ir \
  --ckpt /abs/path/to/last.ckpt \
  --model MoCE_IR_S \
  --benchmarks paired_jsonl \
  --meta test_GGT_500.jsonl \
  --save_results

# QwenIR (inference needs base model dir + LoRA weights)
bash test.sh --method qwenir \
  --test-jsonl test_GGT_500.jsonl \
  --ckpt /abs/path/to/pytorch_lora_weights.safetensors \
  --base-model /abs/path/to/Qwen-Image-Edit-2511 \
  --results-dir ./results_qwenir

# Flux-ControlNet (inference needs base FLUX model dir + ControlNet checkpoint)
bash test.sh --method flux-controlnet \
  --test-jsonl test_GGT_500.jsonl \
  --ckpt /abs/path/to/checkpoint-200001 \
  --flux-pretrained-model /abs/path/to/FLUX.1-dev \
  --results-dir ./results_flux_controlnet
```

---

<a id="contact"></a>
## &#x1F4EE; Contact

**TODO**: Add contact email(s).

<a id="citation"></a>
## &#x1F4DA; Citation

**TODO**: Add BibTeX for GGT-100K.

## &#x2696;&#xFE0F; License

**TODO**: Add repository / dataset license terms.


