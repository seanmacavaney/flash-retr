FlashRetrieve + PyTerrier
=================================================

`flash-retr <https://github.com/seanmacavaney/flash-retr>`__ (FlashRetrieve) is a GPU engine for **exact** top-k
retrieval over sparse indexes: BM25, SPLADE and other learned-sparse representations. On MS MARCO (8.8M passages),
it retrieves the exact top 10 in about 35 µs per query for BM25 and 60 µs per query for SPLADE-v3 on a single
RTX 5090.

Documents are grouped into blocks. Each block gets an upper bound on its score from the query terms' maximum
impacts, and blocks that cannot beat the current k-th score are skipped. Two algorithms are available:

- ``'bm'`` (default): block-max retrieval with early termination. First, the bounds of all blocks are computed from
  a compact block-max index. Then the blocks are scored, those with the highest bounds first, stopping once no
  remaining block can enter the top k.
- ``'scan'``: every block in index order, skipping those whose bound is below the current k-th score.

Both return the exact top k: the same documents and scores as an exhaustive search, up to ties at the k-th score.

The index, :class:`~flash_retr.FlashIndex`, is a PyTerrier :class:`~pyterrier.Artifact`, and its retrievers are
PyTerrier :class:`~pyterrier.Transformer` objects, so they can be used in pipelines, ``pt.Experiment``, and so on.

Installation
-------------------------------------------------

.. code-block:: console
   :caption: Install ``flash_retr`` with ``pip``

   pip install "flash_retr[pyterrier]"

The ``pyterrier`` extra is needed for use with PyTerrier (DataFrame retrieval, pipelines, ``from_hf`` / ``to_hf``).

Building an index needs no GPU. Retrieval runs on one of the following backends, chosen automatically (CUDA or HIP
when such a GPU is visible, otherwise OpenCL) or with the ``implementation`` option of
:meth:`~flash_retr.FlashIndex.retriever`:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Backend
     - ``implementation``
     - Requirements
   * - NVIDIA GPUs (CUDA)
     - ``'cuda'``
     - A GPU of the Ampere generation or newer (RTX 30xx / A-series and later; ``'scan'`` needs their larger shared
       memory, ``'bm'`` also runs on older cards) with a recent driver, and something to compile the kernels with
       at first use: either a CUDA toolkit's ``nvcc`` or the NVRTC wheel (``pip install flash_retr[nvrtc]``).
   * - AMD GPUs (HIP), experimental
     - ``'hip'``
     - `numba-hip <https://github.com/ROCm/numba-hip>`__ and ROCm (``hipcc`` or ``libhiprtc``).
   * - OpenCL
     - ``'opencl'``
     - Any OpenCL 1.2 device, including CPU runtimes such as PoCL: ``pip install flash_retr[opencl]``.
   * - Apple GPUs (Metal)
     - ``'metal'``
     - ``pip install flash_retr[metal]``.

With CUDA, ``nvcc`` is found through ``$FLASH_RETR_NVCC``, ``$CUDA_HOME/bin``, ``PATH`` or ``/usr/local/cuda*``.
Compiled kernels are cached in ``~/.cache/flash-retr-cuda`` (``$FLASH_RETR_CUDA_CACHE``). Device memory, streams and
launches go straight through the CUDA driver, so the driver is all the runtime needs.

Prebuilt Indexes
-------------------------------------------------

MS MARCO passage indexes are available on the Hugging Face Hub:

.. list-table::
   :header-rows: 1

   * - Index
     - Documents
   * - `macavaney/msmarco-passage.bm25.flash <https://huggingface.co/datasets/macavaney/msmarco-passage.bm25.flash>`__
     - 8,841,823
   * - `macavaney/msmarco-passage.splade-v3.flash <https://huggingface.co/datasets/macavaney/msmarco-passage.splade-v3.flash>`__
     - 8,841,823
   * - `macavaney/msmarco-passage-v2.bm25.flash <https://huggingface.co/datasets/macavaney/msmarco-passage-v2.bm25.flash>`__
     - 138,364,198
   * - `macavaney/msmarco-passage-v2.splade-v3.flash <https://huggingface.co/datasets/macavaney/msmarco-passage-v2.splade-v3.flash>`__
     - 138,364,198

Load one with :meth:`pt.Artifact.from_hf <pyterrier.Artifact.from_hf>`. For example, SPLADE-v3 retrieval with the
`pyterrier-splade <https://github.com/cmacdonald/pyt_splade>`__ query encoder:

.. code-block:: python
   :caption: SPLADE-v3 retrieval over a prebuilt FlashRetrieve index

   import pyterrier as pt
   from pyterrier_splade import Splade

   index = pt.Artifact.from_hf('macavaney/msmarco-passage.splade-v3.flash')
   splade = Splade('naver/splade-v3')
   pipeline = splade.query_encoder() >> index.retriever(num_results=1000)

   dataset = pt.get_dataset('irds:msmarco-passage/dev/small')
   pipeline(dataset.get_topics())

Indexing
-------------------------------------------------

An index is built from ``{"docno": str, "toks": {token: impact}}`` records, such as the output of a learned-sparse
document encoder:

.. code-block:: python
   :caption: Build a FlashRetrieve index from records

   from flash_retr import FlashIndex

   index = FlashIndex('my-index.flash')
   index.index([
       {'docno': 'd1', 'toks': {'gpu': 1.7, 'retrieval': 2.1, 'fast': 0.4}},
       {'docno': 'd2', 'toks': {'sparse': 1.2, 'retrieval': 0.9}},
   ])

The index can also be the last stage of a PyTerrier indexing pipeline:

.. code-block:: python
   :caption: Index MS MARCO with SPLADE and FlashRetrieve

   import pyterrier as pt
   from pyterrier_splade import Splade
   from flash_retr import FlashIndex

   splade = Splade()
   pipeline = splade.doc_encoder() >> FlashIndex('msmarco-passage.splade.flash')
   pipeline.index(pt.get_dataset('irds:msmarco-passage').get_corpus_iter())

Impacts are stored as float16. Documents are grouped into tiles of 65,536; each full tile is reordered by recursive
graph bisection as it is written, which is what makes the block bounds tight. The block-max index and the run lookup
table are derived on first use and stored with the index.

:meth:`FlashIndex.indexer(mode=...) <flash_retr.FlashIndex.indexer>` controls what happens to an existing index:
``'create'`` (the default; the index must not exist yet), ``'overwrite'`` (replace it) or ``'append'`` (add
documents after the existing ones). :meth:`~flash_retr.FlashIndexer.index_forward` builds an index in bulk from a
forward index (per-document vectors stored as CSR batches) rather than from one record per document. The same is
available from the command line, which also builds the block-max index:

.. code-block:: console

   python -m flash_retr.forward msmarco-passage.splade-v3.fwd msmarco-passage.splade-v3.flash

:meth:`~flash_retr.FlashIndex.delete` soft-deletes documents by docno: retrievers opened afterwards never return
them (their postings stay in the index).

Retrieval
-------------------------------------------------

:meth:`~flash_retr.FlashIndex.retriever` returns a :class:`~flash_retr.FlashRetriever`. Its input is a query frame
with a ``query_toks`` column of ``{token: weight}`` dictionaries (for instance, from a learned-sparse query
encoder), and its output has ``qid``, ``docno`` and ``score`` columns. Queries may have up to 256 terms.

.. code-block:: python
   :caption: Retrieval with FlashRetrieve

   import pandas as pd

   retriever = index.retriever(num_results=10)        # algorithm='bm' on the first GPU
   retriever(pd.DataFrame([
       {'qid': '1', 'query_toks': {'gpu': 1.0, 'retrieval': 0.8}},
   ]))
   #   qid docno     score
   # 0   1    d1  ...
   # 1   1    d2  ...

   pipeline = splade.query_encoder() >> retriever
   pipeline.search('what is a gpu')

The main options of :meth:`~flash_retr.FlashIndex.retriever` are:

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Option
     - Default
     - Description
   * - ``num_results``
     - ``10``
     - k, at most 4096; ``-1`` with ``algorithm='scan'`` returns every matching document, sorted by score
   * - ``algorithm``
     - ``'bm'``
     - ``'bm'`` or ``'scan'`` (see above)
   * - ``implementation``
     - auto
     - ``'cuda'``, ``'hip'`` (experimental), ``'opencl'`` or ``'metal'``
   * - ``device``
     - current
     - Which GPU (or OpenCL / Metal device) to run on
   * - ``max_batch``
     - ``8``
     - Queries per GPU launch; larger batches raise throughput
   * - ``num_docs``
     - all
     - Search only the first ``num_docs`` documents (a multiple of 65,536)
   * - ``toks_inmem``
     - auto
     - Load the vocabulary into memory (``True``) or memory-map it (``False``)

A saved index can be loaded again with ``FlashIndex(path)`` or ``pt.Artifact.load(path)``, and shared with
:meth:`~pyterrier.Artifact.to_hf`.

Multiple GPUs
-------------------------------------------------

:meth:`~flash_retr.FlashIndex.multi_retriever` splits the index into one contiguous range of tiles per GPU with
about equal postings. Every GPU searches its range and the per-GPU top k are merged on the host, so the result is
still exact. This also makes room for collections that do not fit in one GPU's memory.

.. code-block:: python
   :caption: Retrieval over several GPUs

   retriever = index.multi_retriever(num_results=10)                     # every visible GPU
   retriever = index.multi_retriever([0, 1], num_results=10, max_batch=32)

Indexes Larger than GPU Memory (CUDA)
-------------------------------------------------

With CUDA, an index that does not fit on the GPU is still searched. The lookup tables, skiplists, block-max index and
query state go to the GPU, then the document postings tile by tile, as many as fit. The rest stay in page-locked host
memory that the GPU reads over PCIe, and a warning says how much. Results are still exact; searches are slower by what
they read over the bus (``'bm'`` reads only the blocks it scores).

.. code-block:: python
   :caption: Controlling how much of the index is placed on the GPU

   retriever = index.retriever(num_results=10)                              # whatever does not fit stays on the host
   retriever = index.retriever(num_results=10, max_gpu_mem_gb=20)           # at most 20 GB of GPU memory
   retriever = index.retriever(num_results=10, enable_host_postings=False)  # all on the GPU, or a MemoryError
   retriever = index.multi_retriever(num_results=10, max_gpu_mem_gb=40)     # per GPU

The host must hold what the GPUs do not, and that memory stays locked while the retriever lives.

API Documentation
-------------------------------------------------

.. autoclass:: flash_retr.FlashIndex
   :members: index, indexer, retriever, multi_retriever, delete, prefix, build, search
   :undoc-members:

.. autoclass:: flash_retr.FlashIndexer
   :members: index, index_forward
   :undoc-members:

.. autoclass:: flash_retr.FlashRetriever
   :class-doc-from: class
   :members: search, search_ids, search_ids_batch, delete, reload_deleted

   :param index: The :class:`~flash_retr.FlashIndex` to search.
   :param num_results: k, the number of results per query (default 10, at most 4096), or ``-1`` with
      ``algorithm='scan'`` for every document with a non-zero score, sorted by score (descending; ties by doc id).
   :param algorithm: ``'bm'`` (default): block-max ordering with early termination. ``'scan'``: every block in index
      order, skipped when its bound cannot beat the current k-th score.
   :param implementation: ``'cuda'``, ``'hip'``, ``'opencl'`` or ``'metal'``. ``None`` (default): ``'hip'`` or
      ``'cuda'`` when such a GPU is visible, otherwise ``'opencl'``. ``'cuda'`` vs ``'hip'`` is fixed when
      ``flash_retr`` is imported (environment variable ``FLASH_RETR_BACKEND``).
   :param device: The device to run on: a device index for ``'cuda'`` / ``'hip'``; for ``'opencl'`` an index into
      ``flash_retr.opencl.devices()`` or a ``pyopencl.Device``; for ``'metal'`` an index into
      ``flash_retr.metal.devices()`` or an ``MTLDevice``. ``None``: the current CUDA device, ``PYOPENCL_CTX`` or the
      first GPU, or the system default Metal device.
   :param max_batch: Queries per launch (default 8).
   :param num_docs: Search only the first ``num_docs`` documents, a multiple of the index's tile size (or all of them).
      Results keep their doc ids, and impacts are the full index's.
   :param tiles: ``(t0, t1)``: search only tiles ``[t0, t1)`` (used by :class:`~flash_retr.MultiDeviceRetriever`).
   :param toks_inmem: How the vocabulary is read: ``True`` loads it into memory (fastest per query), ``False``
      memory-maps it (opens at once, pages shared across processes), ``None`` (default) picks based on its size.
   :param max_gpu_mem_gb: (``'cuda'``) The most GPU memory, in GB, this retriever may take; postings that do not fit
      stay in page-locked host memory. ``None`` (default): what is free on the GPU, less a reserve
      (``FLASH_RETR_GPU_RESERVE_GB``, default 1). ``0``: every posting in host memory.
   :param enable_host_postings: (``'cuda'``) ``False`` puts the whole index on the GPU, or raises a ``MemoryError``.

.. autoclass:: flash_retr.MultiDeviceRetriever
   :members: search, search_ids, search_ids_batch
   :undoc-members:

References
-------------------------------------------------

.. cite:: macavaney2026flashretrieve
   :citation: MacAvaney et al. FlashRetrieve: Ultrafast and High-Throughput Sparse Retrieval using GPU Acceleration. arXiv 2026.
   :link: https://arxiv.org/abs/2612.04332

   @misc{macavaney2026flashretrieveultrafasthighthroughputsparse,
         title={FlashRetrieve: Ultrafast and High-Throughput Sparse Retrieval using GPU Acceleration},
         author={Sean MacAvaney and Maik Fröbe and Ferdinand Schlatt and Antonio Mallia and Benno Stein and Nicola Tonellotto},
         year={2026},
         eprint={2612.04332},
         archivePrefix={arXiv},
         primaryClass={cs.IR},
         url={https://arxiv.org/abs/2612.04332},
   }
