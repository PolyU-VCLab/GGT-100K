# Recognize Anything (RAM) — bundled inference code

This directory contains the **Python code** for [Recognize Anything](https://github.com/xinyu1205/recognize-anything) used by `train_controlnet_flux_ir.py` / `test_controlnet_flux_ir.py` to auto-tag GT images during training and validation.

## What is bundled vs external

| Item | Location |
|------|----------|
| **Code** (this repo) | `flux-controlnet/ram/` |
| **Checkpoint** (weights, not in repo) | Pass `--ram_path` or `train.sh --flux-ram-path` |

On this cluster, the default checkpoint path is resolved by `train.sh` / `test.sh`:

`/home/notebook/data/group/wry/diffusers_srdpo/preset/models/ram_swin_large_14m.pth`

## Dependencies

```bash
pip install timm loralib
```

## License

RAM is from the Recognize Anything project; see the upstream repository for license terms.
