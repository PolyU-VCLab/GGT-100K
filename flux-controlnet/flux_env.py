"""Environment checks for flux-controlnet (bitsandbytes / diffusers compatibility)."""
from __future__ import annotations

import os
import subprocess
import sys


def _bitsandbytes_import_ok() -> bool:
    """Import bitsandbytes in a child process (native abort cannot be caught in-process)."""
    env = os.environ.copy()
    code = (
        "import bitsandbytes as bnb; "
        "import torch; "
        "p=torch.nn.Parameter(torch.randn(2,2,device='cuda')); "
        "bnb.optim.Adam8bit([p]).step(); "
        "print('ok')"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0 and "ok" in (proc.stdout or "")


def ensure_bitsandbytes_safe_for_diffusers() -> bool:
    """
    diffusers>=0.37 imports bitsandbytes from quantizers when the package is installed.
    A broken bitsandbytes install aborts the process with no Python traceback.
    If import fails, tell diffusers bitsandbytes is unavailable before model imports.
    """
    if _bitsandbytes_import_ok():
        return True

    import diffusers.utils.import_utils as import_utils

    import_utils._bitsandbytes_available = False
    return False


def diagnose_flux_env() -> int:
    print("=== flux-controlnet environment ===")
    import torch

    print(f"python: {sys.version.split()[0]}")
    print(f"torch: {torch.__version__} (cuda {torch.version.cuda})")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  [{i}] {torch.cuda.get_device_name(i)}")

    nvjit = "/usr/local/lib/python3.10/site-packages/nvidia/nvjitlink/lib/libnvJitLink.so.12"
    print(f"libnvJitLink.so.12: {'found' if os.path.isfile(nvjit) else 'MISSING'}")
    print(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', '')}")

    try:
        import diffusers

        print(f"diffusers: {diffusers.__version__}")
    except Exception as exc:
        print(f"diffusers import FAILED: {exc}")
        return 1

    bnb_ok = _bitsandbytes_import_ok()
    print(f"bitsandbytes subprocess test: {'OK' if bnb_ok else 'FAILED'}")
    if not bnb_ok:
        print("  -> diffusers will skip bitsandbytes; use --no-use-8bit-adam for training")

    try:
        ensure_bitsandbytes_safe_for_diffusers()
        from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL  # noqa: F401

        print("diffusers AutoencoderKL import: OK")
    except Exception as exc:
        print(f"diffusers model import FAILED: {exc}")
        return 1

    print("=== all checks passed ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(diagnose_flux_env())
