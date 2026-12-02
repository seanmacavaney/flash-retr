"""An index's vocabulary (token string <-> token id), stored as tok.npids: an npids lookup with an inverse index.

Opening it (open_vocab) picks how to read it by size:
- up to dict_max() tokens (env FLASH_RETR_TOK_DICT_MAX; default 2^22): loaded into a dict (DictVocab), the fastest per
  query; ~100 bytes and well under a microsecond of load per token;
- larger: used memory-mapped (NpidsVocab): opens in well under a millisecond and its pages are shared by every process,
  a few microseconds more per query. (CW22 BM25 2^29, 232M tokens, as a dict: 84 s and 25 GB per process.)

"""
import itertools
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

NPIDS = 'tok.npids'
BATCH = 1 << 16   # tokens per npids read / write call


def dict_max():
    """Vocabularies of at most this many tokens are read into a dict; larger ones are used memory-mapped."""
    return int(os.environ.get('FLASH_RETR_TOK_DICT_MAX', 1 << 22))


class Vocab(Mapping):
    """token (str) -> id, read only; iterates tokens in id order. ``ids`` / ``tokens`` are the batch forms.
    ``path``: the file it was read from."""
    path = None

    def ids(self, tokens):
        """Ids of ``tokens`` (an iterable of str) as an int64 array, -1 for tokens not in the vocabulary."""
        raise NotImplementedError

    def tokens(self, ids):
        """Token strings of ``ids`` (an int array) as a list."""
        raise NotImplementedError

    def __getitem__(self, t):
        i = int(self.ids([t])[0])
        if i < 0:
            raise KeyError(t)
        return i

    def __contains__(self, t):
        return isinstance(t, str) and int(self.ids([t])[0]) >= 0


class DictVocab(Vocab):
    """In memory: from a list of tokens (a small tok.npids)."""

    def __init__(self, tokens, path=None):
        self.path = path
        self._list = tokens
        self._map = {t: i for i, t in enumerate(tokens)}
        self._arr = None

    def __len__(self):
        return len(self._list)

    def __iter__(self):
        return iter(self._list)

    def __getitem__(self, t):
        return self._map[t]

    def __contains__(self, t):
        return t in self._map

    def get(self, t, default=None):
        return self._map.get(t, default)

    def ids(self, tokens):
        g = self._map.get
        return np.fromiter((g(t, -1) for t in tokens), dtype=np.int64)

    def tokens(self, ids):
        if self._arr is None:
            self._arr = np.asarray(self._list, dtype=object)
        return self._arr[np.asarray(ids, dtype=np.int64)].tolist()


class NpidsVocab(Vocab):
    """Memory-mapped tok.npids."""

    def __init__(self, path):
        from npids import Lookup
        self.path = path
        self._lk = Lookup(str(path))
        self._n = len(self._lk)

    def __len__(self):
        return self._n

    def __iter__(self):
        for s in range(0, self._n, BATCH):
            yield from self._lk.fwd.lookup(np.arange(s, min(self._n, s + BATCH))).tolist()

    def get(self, t, default=None):
        i = int(self.ids([t])[0])
        return default if i < 0 else i

    def ids(self, tokens):
        tokens = list(tokens)
        if not tokens:
            return np.empty(0, dtype=np.int64)
        return np.asarray(self._lk.inv.lookup(tokens), dtype=np.int64)

    def tokens(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        return self._lk.fwd.lookup(ids).tolist() if len(ids) else []


def open_vocab(path, inmem=None):
    """The vocabulary of the index at ``path`` (its tok.npids), or None when it has none: in memory (a dict) when
    ``inmem`` is True, memory-mapped when it is False; None: in memory up to dict_max() tokens."""
    f = Path(path) / NPIDS
    if not f.exists():
        return None
    v = NpidsVocab(f)
    if inmem is None:
        inmem = len(v) <= dict_max()
    return DictVocab(list(v), f) if inmem else v


def _fsync_replace(tmp, dst):
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, dst)


def _write_npids(dst, tokens, append=False):
    """tokens -> dst (with an inverse index), atomically: built at dst.tmp and renamed (a new inode: hard links to the
    old file keep it); append: added to dst in place (npids commits on close)."""
    from npids import Lookup
    dst = Path(dst)
    target = dst if append else dst.with_name(dst.name + '.tmp')
    if not append and target.exists():
        target.unlink()   # npids builders append to an existing file
    it = (str(t) for t in tokens)
    with Lookup.builder(str(target), build_inv=True) as b:
        while True:
            chunk = list(itertools.islice(it, BATCH))
            if not chunk:
                break
            b.add_many(chunk)
    if not append:
        _fsync_replace(target, dst)


def write_vocab(path, tokens):
    """Write ``tokens`` (str, in id order; any iterable) as the tok.npids of the index at ``path``. -> its path."""
    path = Path(path)
    _write_npids(path / NPIDS, tokens)
    return path / NPIDS


def extend_vocab(path, base, new_tokens):
    """Add ``new_tokens`` (ids len(base)...) to the vocabulary ``base`` (open_vocab(path), or None) of the index at
    ``path``. A tok.npids that is not hard-linked elsewhere is appended to in place; otherwise it is written anew
    (other indexes sharing the old file keep it). -> the file."""
    path = Path(path)
    new_tokens = list(new_tokens)
    f = path / NPIDS
    if base is not None and f.exists():
        if not new_tokens:
            return f
        if os.stat(f).st_nlink == 1:
            _write_npids(f, new_tokens, append=True)
            return f
    return write_vocab(path, itertools.chain(base if base is not None else (), new_tokens))
