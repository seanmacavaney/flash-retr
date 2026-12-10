# flash-retr

[![PyPI](https://img.shields.io/pypi/v/flash-retr)](https://pypi.org/project/flash-retr/)
[![test](https://github.com/seanmacavaney/flash-retr/actions/workflows/test.yml/badge.svg)](https://github.com/seanmacavaney/flash-retr/actions/workflows/test.yml)

Exact top-k retrieval on GPUs for sparse retrieval (BM25, SPLADE, etc).

Documents are grouped into blocks. Each block gets an upper bound on its score from the query terms' maximum
impacts, and blocks that cannot beat the current k-th score are skipped. There are two algorithms:

- **`bm`** (default): block-max retrieval with early termination. First, the bounds of all blocks are computed from
  a compact block-max index. Then the blocks are scored, those with the highest bounds first, stopping once no
  remaining block can enter the top k.
- **`scan`**: every block in index order, skipping those whose bound is below the current k-th score.

Both return the exact top k: the same documents and scores as an exhaustive search, up to ties at the k-th score.
The index is held in GPU memory; with CUDA, an index too large for the GPU is still searched, with part of it read
from host memory ([below](#indexes-larger-than-gpu-memory-cuda)).

It integrates with [PyTerrier](https://github.com/terrier-org/pyterrier): the index is a `pt.Artifact`, the retriever
a `pt.Transformer`.

## Install

```bash
pip install "flash_retr[pyterrier]"
```

The `pyterrier` extra adds PyTerrier, pandas and pyarrow: DataFrame retrieval, pipelines, and `from_hf` / `to_hf`.
Without it (`pip install flash_retr`), the core API (`FlashIndex`, `build`, `retriever()`, `search`, `search_ids`) still
works, and the PyTerrier-only parts raise an `ImportError`.

Requirements:

- **NVIDIA (CUDA)**: a GPU of the Ampere generation or newer (RTX 30xx / A-series and later; `scan` needs their
  larger shared memory, `bm` also runs on older cards) with a recent driver, and something to compile the kernels with at first use: either a CUDA toolkit's `nvcc` (found through
  `$FLASH_RETR_NVCC`, `$CUDA_HOME/bin`, `PATH` or `/usr/local/cuda*`), or the NVRTC wheel:
  `pip install flash_retr[nvrtc]`. Compiled kernels are cached in `~/.cache/flash-retr-cuda`
  (`$FLASH_RETR_CUDA_CACHE`). Device memory, streams and launches go straight through the CUDA driver
  (`libcuda`), so the driver is all the runtime needs.
- **AMD (HIP)**, experimental: [numba-hip](https://github.com/ROCm/numba-hip) and ROCm (`hipcc` or `libhiprtc`).
- **OpenCL** (any OpenCL 1.2 device): `pip install flash_retr[opencl]`.
- **Apple GPUs (Metal)**: `pip install flash_retr[metal]`.

Building an index needs no GPU.

## Build an index

Documents are `{"docno": str, "toks": {token: impact}}` records, e.g. the output of a learned-sparse encoder:

```python
from flash_retr import FlashIndex

index = FlashIndex('msmarco.flash')
index.index([
    {'docno': 'd1', 'toks': {'gpu': 1.7, 'retrieval': 2.1, 'fast': 0.4}},
    {'docno': 'd2', 'toks': {'sparse': 1.2, 'retrieval': 0.9}},
])
```

or as the last stage of a PyTerrier indexing pipeline:

```python
import pyterrier as pt
from pyt_splade import Splade   # any encoder that produces a `toks` column

splade = Splade()
pipeline = splade.doc_encoder() >> FlashIndex('msmarco.flash')
pipeline.index(pt.get_dataset('irds:msmarco-passage').get_corpus_iter())
```

A forward index (per-document vectors stored as CSR batches) is read in bulk, without a
record per document:

```python
index.indexer().index_forward('msmarco-passage.splade-v3.fwd')
```

```bash
python -m flash_retr.forward msmarco-passage.splade-v3.fwd msmarco-passage.splade-v3.flash   # + its block-max index
```

`index.indexer(mode='append')` adds documents to an existing index, `mode='overwrite'` replaces it, and
`index.delete(docnos)` soft-deletes documents (they are never returned again; their postings stay).

Impacts are stored as float16. Documents are grouped into tiles of 65,536; each full tile is reordered by recursive
graph bisection as it is written, which is what makes the block bounds tight. The block-max index and the run lookup
table are derived on first use and stored with the index.

## Search

```python
retriever = index.retriever(num_results=10)             # algorithm='bm' on the first GPU
pipeline = splade.query_encoder() >> retriever          # queries need a `query_toks` column
pipeline.search('what is a gpu')

import pandas as pd
retriever(pd.DataFrame([{'qid': '1', 'query_toks': {'gpu': 1.0, 'retrieval': 0.8}}]))
#   qid docno     score
```

`index.retriever(...)` options:

| option | default | |
|---|---|---|
| `num_results` | 10 | k, at most 4096; `-1` with `algorithm='scan'` returns every matching document, sorted |
| `algorithm` | `'bm'` | `'bm'` or `'scan'` |
| `implementation` | auto | `'cuda'`, `'hip'` (experimental), `'opencl'` or `'metal'` |
| `device` | current | which GPU |
| `max_batch` | 8 | queries per GPU launch; larger batches raise throughput |
| `num_docs` | all | search only the first `num_docs` documents (a multiple of 65,536) |
| `toks_inmem` | auto | load the vocabulary into memory (`True`) or memory-map it (`False`) |

Queries may have up to 256 terms. A saved index can be loaded with `pt.Artifact.load(path)` or `FlashIndex(path)`.

## Prebuilt indexes

MS MARCO passage indexes are on the Hugging Face Hub:

| index | documents |
|---|---|
| [`macavaney/msmarco-passage.bm25.flash`](https://huggingface.co/datasets/macavaney/msmarco-passage.bm25.flash) | 8,841,823 |
| [`macavaney/msmarco-passage.splade-v3.flash`](https://huggingface.co/datasets/macavaney/msmarco-passage.splade-v3.flash) | 8,841,823 |
| [`macavaney/msmarco-passage-v2.bm25.flash`](https://huggingface.co/datasets/macavaney/msmarco-passage-v2.bm25.flash) | 138,364,198 |
| [`macavaney/msmarco-passage-v2.splade-v3.flash`](https://huggingface.co/datasets/macavaney/msmarco-passage-v2.splade-v3.flash) | 138,364,198 |

```python
import pyterrier as pt
index = pt.Artifact.from_hf('macavaney/msmarco-passage.splade-v3.flash')
retriever = index.retriever(num_results=10)
```

## Multiple GPUs

```python
retriever = index.multi_retriever(num_results=10)        # every visible GPU
retriever = index.multi_retriever([0, 1], num_results=10, max_batch=32)
```

The index is split into one contiguous range of tiles per GPU with about equal postings; every GPU searches its range
and the per-GPU top k are merged on the host. The result is still exact. This also makes room for collections that
do not fit one GPU's memory.

## Indexes larger than GPU memory (CUDA)

An index that does not fit is still searched: the run and skiplist lookups, the skiplists, the block-max index and the
query state go to the GPU, then the document postings tile by tile from the first, as many as fit. The rest stay in
page-locked host memory that the GPU reads over PCIe, and a warning says how much. Results are exact; searches are
slower by what they read over the bus (bm reads only the blocks it scores).

```python
retriever = index.retriever(num_results=10)                          # default: whatever does not fit stays on the host
retriever = index.retriever(num_results=10, max_gpu_mem_gb=20)       # at most 20 GB of GPU memory
retriever = index.retriever(num_results=10, enable_host_postings=False)   # all on the GPU, or a MemoryError
retriever = index.multi_retriever(num_results=10, max_gpu_mem_gb=40)      # per GPU
```

The host must hold what the GPUs do not (locked while the retriever lives).

## License

MIT
