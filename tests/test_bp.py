"""Per-tile graph bisection (flash_retr/bp.py): it lowers a shuffled tile's log-gap cost, and a tile's order does
not depend on the number of threads."""
import numba as nb
import numpy as np
import pytest

from flash_retr import bp


def synthetic_tile(T=4096, terms=600, seed=0):
    """Postings of a tile whose documents fall into topics (each topic's terms mostly in its documents), shuffled."""
    rng = np.random.default_rng(seed)
    topic = rng.integers(0, 16, T)
    tok, doc = [], []
    for t in range(terms):
        docs = np.flatnonzero((topic == t % 16) & (rng.random(T) < 0.3) | (rng.random(T) < 0.01))
        tok.append(np.full(len(docs), t))
        doc.append(docs)
    return np.concatenate(tok), np.concatenate(doc), T


def cost(tok, doc, new):
    """Log-gap cost of the order ``new`` (old -> new offset)."""
    d = new[doc]
    o = np.lexsort((d, tok))
    t, d = tok[o], d[o]
    first = np.ones(len(t), bool)
    first[1:] = t[1:] != t[:-1]
    return float(np.log2(np.where(first, d + 1, np.diff(d, prepend=0)) + 1.0).sum())


def test_reorders():
    tok, doc, T = synthetic_tile()
    new = bp.tile_order(tok, doc, T)
    assert sorted(new.tolist()) == list(range(T))
    assert cost(tok, doc, new) < 0.9 * cost(tok, doc, np.arange(T))


@pytest.mark.parametrize('seed', [0, 1])
def test_same_order_on_any_number_of_threads(seed):
    tok, doc, T = synthetic_tile(seed=seed)
    n0 = nb.get_num_threads()
    try:
        orders = []
        for n in sorted({1, 2, n0}):
            nb.set_num_threads(n)
            orders.append(bp.tile_order(tok, doc, T))
    finally:
        nb.set_num_threads(n0)
    assert all(np.array_equal(orders[0], o) for o in orders[1:])
