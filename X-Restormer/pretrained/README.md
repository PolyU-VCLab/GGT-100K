# X-Restormer: pretrained checkpoints

This open-source package does **NOT** ship any pretrained weights (e.g. `.pth/.pt`) to keep the repository lightweight and avoid license issues.

Please download your checkpoints and place them under this folder.

Recommended filenames (to match the default YAML templates):

```text
pretrained/
  XRestormer.pth
  NAFNet.pth
  PromptIR.pth
  MPRNet.pth
  SwinIR.pth
```

Update the checkpoint path in YAML:

- **Test (Inference)**: `../options/test/*.yml` → `path.pretrain_network_g`
- **Train (optional finetune/resume)**: `../options/train/*.yml` → `path.pretrain_network_g` / `path.resume_state`

---

## Training

We provide **one training entry per model** (JSONL paired training).

YAMLs:

- XRestormer: `../options/train/006_xrestormer_jsonl_restore.yml`
- NAFNet: `../options/train/007_nafnet_jsonl_restore.yml`
- PromptIR: `../options/train/008_promptir_jsonl_restore.yml`
- SwinIR: `../options/train/009_swinir_jsonl_restore.yml`
- MPRNet: `../options/train/A11_MPRNet_SR_bs16p192.yml`

Required edits in the chosen YAML:

- `datasets.train.jsonl_file`: `/path/to/train_pairs.jsonl`
- `datasets.val_1.jsonl_file`: `/path/to/val_pairs.jsonl`

### Option A: unified launcher (recommended)

From `GGT-100K/`:

```bash
bash train.sh --method xrestormer:swinir \
  --train-jsonl /path/to/train_pairs.jsonl \
  --val-jsonl /path/to/val_pairs.jsonl \
  --gpus 0
```

### Option B: run BasicSR training directly

From `GGT-100K/X-Restormer/`:

```bash
python xrestormer/train.py -opt options/train/009_swinir_jsonl_restore.yml
```

---

## Inference

We provide **one inference entry per model** (JSONL paired testing).

YAMLs:

- XRestormer: `../options/test/006_xrestormer_jsonl_restore.yml`
- NAFNet: `../options/test/007_nafnet_jsonl_restore.yml`
- PromptIR: `../options/test/008_promptir_jsonl_restore.yml`
- MPRNet: `../options/test/012_mprnet_jsonl_restore.yml`
- SwinIR: `../options/test/013_swinir_jsonl_restore.yml`

Required edits in the chosen YAML:

- `datasets.test_1.jsonl_file`: `/path/to/test_pairs.jsonl`
- `path.pretrain_network_g`: `pretrained/<your_checkpoint>.pth`

### Option A: unified launcher (recommended)

From `GGT-100K/`:

```bash
bash test.sh --method xrestormer:swinir \
  --test-jsonl /path/to/test_pairs.jsonl \
  --ckpt /abs/path/to/SwinIR.pth \
  --gpus 0
```

### Option B: run BasicSR test directly

From `GGT-100K/X-Restormer/`:

```bash
python xrestormer/test.py -opt options/test/013_swinir_jsonl_restore.yml
```

