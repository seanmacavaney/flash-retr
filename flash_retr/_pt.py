"""Optional PyTerrier integration.

With PyTerrier installed (``pip install "flash_retr[pyterrier]"``), the classes here are PyTerrier's own
``Transformer``, ``Indexer`` and ``Artifact``, so FlashIndex and the retrievers are ordinary PyTerrier transformers and
artifacts. Without it, they are minimal stand-ins: the core API (``FlashIndex(path)``, ``indexer().index()``,
``build``, ``retriever()``, ``search``, ``search_ids``, ``search_ids_batch``) works, and the PyTerrier-only parts
(DataFrame ``transform``, pipelines, ``from_hf`` / ``to_hf`` and the other artifact loaders) raise an ImportError.
"""
from pathlib import Path

try:
    import pyterrier as _pt
except ImportError:
    _pt = None

HAS_PYTERRIER = _pt is not None


def require(what):
    """Raise an ImportError naming ``what`` unless PyTerrier is installed."""
    if not HAS_PYTERRIER:
        raise ImportError(f'{what} requires PyTerrier; install it with: pip install "flash_retr[pyterrier]"')


if HAS_PYTERRIER:
    Transformer = _pt.Transformer
    Indexer = _pt.Indexer
    Artifact = _pt.Artifact
else:
    class Transformer:
        """Stand-in for pyterrier.Transformer when PyTerrier is not installed."""

        def transform(self, inp):
            require(f'{type(self).__name__}.transform')

        def __call__(self, inp):
            require(f'Calling {type(self).__name__} on a DataFrame')

    class Indexer(Transformer):
        """Stand-in for pyterrier.Indexer when PyTerrier is not installed."""

    def _artifact_stub(name):
        def stub(self_or_cls, *args, **kwargs):
            owner = self_or_cls if isinstance(self_or_cls, type) else type(self_or_cls)
            require(f'{owner.__name__}.{name}')
        stub.__name__ = name
        return stub

    class Artifact:
        """Stand-in for pyterrier.Artifact when PyTerrier is not installed: holds ``path``; loading from and
        publishing to Hugging Face, URLs etc. need PyTerrier."""

        def __init__(self, path):
            self.path = Path(path)

        for _name in ('from_url', 'from_hf', 'from_dataset', 'from_zenodo', 'from_p2p', 'load'):
            locals()[_name] = classmethod(_artifact_stub(_name))
        for _name in ('to_hf', 'to_zenodo', 'to_p2p', 'build_package'):
            locals()[_name] = _artifact_stub(_name)
        del _name
