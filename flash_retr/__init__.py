"""flash-retr: exact top-k retrieval over learned-sparse (SPLADE etc.) and BM25 impact indexes on GPUs."""
__version__ = '0.1.1'

# first: on ROCm, numba-hip has to take over `numba.cuda` before anything imports it
from flash_retr import _backend  # noqa: F401
from flash_retr.index import FlashIndex, FlashIndexer, FlashRetriever
from flash_retr.multidevice import MultiDeviceRetriever

__all__ = ['FlashIndex', 'FlashIndexer', 'FlashRetriever', 'MultiDeviceRetriever']
