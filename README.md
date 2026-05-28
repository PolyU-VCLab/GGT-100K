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


[Xiangtao Kong](https://scholar.google.com/citations?user=lueNzSgAAAAJ&hl=zh-CN)<sup>1,2, &#42</sup> <br>
[Jixin Zhao](https://scholar.google.com/citations?user=0Z89rfUAAAAJ)<sup>1,2, &#42</sup> |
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
- [&#x1F3CB;&#xFE0F; Baseline Training](#training)
- [&#x1F50D; Inference](#inference)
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

<a id="training"></a>
## &#x1F3CB;&#xFE0F; Training


### Baseline Methods Training

We also provide a **minimal baseline training launcher** for the following methods under `GGT-100K/`:

- **DA-CLIP UIR** (`daclip-uir`)
- **FoundIR** (`FoundIR`)
- **MoCE-IR** (`MoCE-IR`)
- **BasicSR family** (`X-Restormer`): XRestormer / NAFNet / PromptIR / MPRNet / SwinIR

All baseline commands are unified in `train.sh` and can be configured via JSONL paths:

- `--train-jsonl`: training pairs JSONL (each line: `{"gt":"...","lq":"..."}`; absolute paths recommended)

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
```

---

<a id="inference"></a>
## &#x1F50D; Inference

All baseline inference commands are unified in `test.sh`.

Common arguments:

- `--test-jsonl`: paired test JSONL (each line: `{"gt":"...","lq":"..."}`; absolute paths recommended)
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

















# GGT-100K：基线方法测试代码整理包

本目录用于**开源发布**时提供可复现的“测试/推理/评估”入口代码。已从原始工程中抽取并清理（删除 `.git`、`results/`、`experiments/`、`checkpoints/`、数据副本与大模型权重等），仅保留运行测试所需的脚本、配置与核心代码。

目录结构：

```text
GGT-100K/
  daclip-uir/
  FoundIR/
  MoCE-IR/
  X-Restormer/        # 包含 5 种测试：XRestormer / NAFNet / PromptIR / MPRNet / SwinIR
  train.sh            # 一键训练入口（选择 method + 指定 JSONL）
  test.sh             # 一键测试入口（选择 method + 指定 JSONL/ckpt）
  README.md
```

## 通用准备

- **Python 环境**：各方法依赖不同，建议为每个子目录单独创建虚拟环境/conda 环境。
- **测试数据（JSONL 清单）**：若你使用本项目已有清单，可直接用默认值；否则请准备一个 JSONL 文件，每行至少包含：

```json
{"lq":"/abs/path/to/LQ.png","gt":"/abs/path/to/GT.png","type":"optional-task-type"}
```

其中 `type` 可选，用于把输出按类别分文件夹保存（不提供则归为 `unknown`）。

- **预训练权重**：本目录**不包含** `.pth/.pt/.ckpt` 等权重文件。请按各方法 README/Release 自行下载，并在配置中填写权重路径。

---

## 统一入口脚本（推荐）

本目录提供统一的 `train.sh` / `test.sh`，用于汇总并启动所有方法的训练/测试命令，并支持通过参数指定数据路径与 checkpoint。

查看帮助：

```bash
cd GGT-100K
bash train.sh --help
bash test.sh --help
```

---

## 1) DA-CLIP UIR（`daclip-uir`）

该方法的测试入口位于：

- `daclip-uir/universal-image-restoration/config/daclip-sde/test.py`

基本用法（示例，以 daclip-sde 为例）：

```bash
cd GGT-100K/daclip-uir/universal-image-restoration/config/daclip-sde
# 1) 安装依赖（依赖文件以该仓库实际提供为准）
# pip install -r ../../requirements.txt

# 2) 修改 options/test.yml 中：数据路径、模型权重路径（pretrain_model 等）
python test.py -opt options/test.yml
```

说明：

- `options/test.yml` 使用的是目录对（`dataroot_LQ/GT`）输入，不是 JSONL。如果你希望统一成 JSONL 输入，需要额外改该项目的数据加载逻辑（本整理包暂未对其做该改造）。

---

## 2) FoundIR（`FoundIR`）

### 测试 Generalist 模型

```bash
cd GGT-100K/FoundIR
# 推荐按其 README 使用 conda 环境：
# conda env create -f environment.yaml

# 放置权重到 ./premodel（或在 test.py 内改路径）
python test.py --dataroot ./dataset --meta ./Testset_meta_info.txt
```

### 训练入口（保留 1 个）

训练入口脚本已放到 `FoundIR/train/train.py`（从原工程复制并保留必要兼容性逻辑）。其 `--meta` 支持两种格式：

- 原版 `.txt`（相对 `--dataroot`）
- **JSONL**（每行 `{"gt":"绝对路径","lq":"绝对路径"}`）

示例：

```bash
cd GGT-100K/FoundIR
python train/train.py --meta /path/to/train_pairs.jsonl --batch_size 80
```

### Specialist 模型（可选）

```bash
cd GGT-100K/FoundIR/specialist_model
pip install -r requirements.txt
python setup.py develop
python inference_lowlight.py
# 或 python inference_weather.py
```

---

## 3) MoCE-IR（`MoCE-IR`）

`MoCE-IR/src/test.py` 支持多种 benchmark；若你希望直接用 JSONL（LQ/GT 配对）测试，可使用其 `paired_jsonl` 数据集逻辑（代码内已包含 `PairedJsonlTestDataset`）。

示例（以 `paired_jsonl` 为例，具体参数以 `MoCE-IR/src/options.py` 的 argparse 为准）：

```bash
cd GGT-100K/MoCE-IR
# 1) 安装依赖：bash install.sh（若该脚本存在且适配你的环境）

# 2) 运行测试（示例）
python src/test.py \\
  --benchmarks paired_jsonl \\
  --ckpt /abs/path/to/your_model.ckpt \\
  --paired_jsonl /abs/path/to/test_manifest.jsonl \\
  --save_results true
```

### 训练入口（保留 1 个）

训练入口脚本已放到 `MoCE-IR/train/train.py`（从原工程复制）。使用方式请参考 `MoCE-IR/README.md`，或直接查看 `MoCE-IR/src/options.py` 的参数说明。

---

## 4) X-Restormer（`X-Restormer`）：5 种测试入口

本目录按“每个模型只保留一个测试 yml”的原则整理。5 个模型分别对应 5 个 JSONL 测试配置：

- **XRestormer**：`options/test/006_xrestormer_jsonl_restore.yml`
- **NAFNet**：`options/test/007_nafnet_jsonl_restore.yml`
- **PromptIR**：`options/test/008_promptir_jsonl_restore.yml`
- **MPRNet**：`options/test/012_mprnet_jsonl_restore.yml`
- **SwinIR**：`options/test/013_swinir_jsonl_restore.yml`

### 运行方式（统一）

1) 编辑对应 yml，填写两项：

- `datasets.test_1.jsonl_file`: 你的测试 JSONL（每行至少包含 `lq`/`gt` 的绝对路径）
- `path.pretrain_network_g`: 模型权重文件路径（`.pth`）

2) 运行：

```bash
cd GGT-100K/X-Restormer

python xrestormer/test.py -opt options/test/013_swinir_jsonl_restore.yml
```

---

## 5) X-Restormer（`X-Restormer`）：5 个训练入口（每模型 1 个）

对应 5 个模型的训练配置（均为 JSONL 配对训练）：

- **XRestormer**：`options/train/006_xrestormer_jsonl_restore.yml`
- **NAFNet**：`options/train/007_nafnet_jsonl_restore.yml`
- **PromptIR**：`options/train/008_promptir_jsonl_restore.yml`
- **SwinIR**：`options/train/009_swinir_jsonl_restore.yml`
- **MPRNet**：`options/train/A11_MPRNet_SR_bs16p192.yml`

使用前主要需要改两项：

- `datasets.train.jsonl_file`: `/path/to/train_pairs.jsonl`
- `datasets.val_1.jsonl_file`: `/path/to/val_pairs.jsonl`

启动训练（单卡示例）：

```bash
cd GGT-100K/X-Restormer
python xrestormer/train.py -opt options/train/006_xrestormer_jsonl_restore.yml
```

## 说明：本整理包做了哪些“清理”

- 删除/不拷贝：`.git`、`results/`、`experiments/`、`checkpoints/`、`dataset(s)/`、`data/` 等大目录
- 删除/不拷贝：`*.pth/*.pt/*.ckpt` 等权重文件与超大文件
- 保留：测试脚本、配置（YAML）、核心模型/数据加载代码、requirements/environment 等依赖描述

>>>>>>> 1b0c351 (Release GGT-100K baseline training and inference code)
