"""flash_retr without PyTerrier: the core API imports and indexes; PyTerrier-only parts raise ImportError."""
import subprocess
import sys

SCRIPT = r'''
import sys
for name in ('pyterrier', 'pyterrier_alpha', 'pandas'):
    sys.modules[name] = None   # import of any of these now raises ImportError
import flash_retr
from flash_retr import FlashIndex, _pt
assert not _pt.HAS_PYTERRIER
idx = FlashIndex.build([{'docno': f'd{i}', 'toks': {f't{i % 7}': 1.0 + i % 3}} for i in range(300)], path=sys.argv[1])
assert idx.built()
for call in (lambda: FlashIndex.from_hf('x/y'), lambda: idx.to_hf('x/y'), lambda: idx.transform(None), lambda: idx(None)):
    try:
        call()
    except ImportError as e:
        assert 'flash-retr[pyterrier]' in str(e), e
    else:
        raise AssertionError('expected ImportError')
print('ok')
'''


def test_without_pyterrier(tmp_path):
    out = subprocess.run([sys.executable, '-c', SCRIPT, str(tmp_path / 'idx')], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'ok'
