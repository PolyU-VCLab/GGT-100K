import importlib.util
from os import path as osp

from basicsr.utils.registry import ARCH_REGISTRY


def _load_external_mambairv2():
    """Load MambaIRv2 implementation from sibling MambaIR project."""
    mamba_arch_path = osp.abspath(
        osp.join(
            osp.dirname(osp.abspath(__file__)),
            '..',
            '..',
            '..',
            'MambaIR',
            'basicsr',
            'archs',
            'mambairv2_arch.py',
        )
    )
    if not osp.isfile(mamba_arch_path):
        raise FileNotFoundError(f'MambaIRv2 arch file not found: {mamba_arch_path}')

    spec = importlib.util.spec_from_file_location('xrestormer_ext_mambairv2_arch', mamba_arch_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Failed to create module spec from: {mamba_arch_path}')

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, 'MambaIRv2'):
        raise ImportError(f'MambaIRv2 not found in external arch module: {mamba_arch_path}')
    return module.MambaIRv2


@ARCH_REGISTRY.register()
class MambaIRv2:
    """Registry bridge for external MambaIRv2 arch.

    Use lazy loading to avoid affecting other training jobs when optional
    dependencies (e.g. mamba_ssm) are not installed.
    """

    def __new__(cls, *args, **kwargs):
        try:
            external_cls = _load_external_mambairv2()
        except ModuleNotFoundError as err:
            if str(err) == "No module named 'mamba_ssm'":
                raise ModuleNotFoundError(
                    "mamba_ssm is required for MambaIRv2. "
                    "Please install it first, e.g. `pip install mamba-ssm`."
                ) from err
            raise
        return external_cls(*args, **kwargs)

