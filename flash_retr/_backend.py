"""GPU backend selection: the CUDA driver on NVIDIA GPUs, numba-hip posing as ``numba.cuda`` on AMD GPUs (ROCm).

Host code allocates and queries devices through ``flash_retr/gpu.py``: on CUDA over ``libcuda`` directly, on ROCm
over numba-hip, whose ``pose_as_cuda()`` makes ``numba.cuda`` resolve to ``numba.hip``; the native engine's driver
library and compiler differ too (see ``flash_retr/cuda/__init__.py``). ``pose_as_cuda()`` has to run before
anything imports ``numba.cuda``, so ``flash_retr/__init__.py`` imports this module first.

``FLASH_RETR_BACKEND`` = ``cuda`` | ``hip`` forces a backend. By default HIP is used when numba-hip is installed and sees a
GPU, CUDA otherwise.
"""
import os

BACKEND = None


def _select():
    want = os.environ.get('FLASH_RETR_BACKEND', 'auto').lower()
    assert want in ('auto', 'cuda', 'hip'), f'FLASH_RETR_BACKEND must be cuda, hip or auto, not {want!r}'
    if want != 'cuda':
        try:
            from numba import hip
        except ImportError as e:
            if want == 'hip':
                raise
            if e.name not in ('numba', 'numba.hip'):
                # numba-hip is installed but broken (e.g. bindings for another ROCm release): say so, not just "no CUDA"
                import warnings
                warnings.warn(f'numba-hip is installed but failed to import, using CUDA: {e}')
        else:
            if want == 'hip' or hip.is_available():
                hip.pose_as_cuda()
                return 'hip'
    return 'cuda'


BACKEND = _select()
IS_HIP = BACKEND == 'hip'
