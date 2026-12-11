import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from deep_gemm._preload import compatible_entries


class TestPreload(unittest.TestCase):
    def test_entry_selection(self):
        key = 'gemm.' + 'a' * 32
        other = 'gemm.' + 'b' * 32
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / name for name in ('first', 'second')]
            for root in roots:
                for name, arch in ((key, '100a'), (other, '90a')):
                    entry = root / 'cache' / name
                    entry.mkdir(parents=True)
                    (entry / '.committed').touch()
                    (entry / 'kernel.cubin').touch()
                    (entry / 'meta.json').write_text(json.dumps({
                        'config': {'include_prefixes': ['deep_gemm/'], 'extra_signature': 'cutlass-test'},
                        'compiler_info': {'version': 'nvcc-test'},
                        'compiler_options': {'arch': arch},
                    }))
            args = roots, ['deep_gemm/'], 'cutlass-test', 'nvcc-test', ('100f', '100a')
            self.assertEqual(list(compatible_entries(*args)), [roots[0] / 'cache' / key])
            (roots[0] / 'cache' / key / '.committed').unlink()
            self.assertEqual(list(compatible_entries(*args)), [roots[1] / 'cache' / key])

    def test_import_stays_lazy(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', DG_JIT_PRELOAD='1')
        subprocess.run([sys.executable, '-c', 'import torch, deep_gemm; assert not torch.cuda.is_initialized()'],
                       env=env, check=True)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10),
                         'requires SM90 or SM100')
    def test_first_gemm_preloads_later_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ('seed', 'preload', 'lazy'):
                env = dict(os.environ, DG_JIT_CACHE_DIR=tmp, DG_JIT_PRELOAD=str(int(mode == 'preload')))
                subprocess.run([sys.executable, __file__, '--worker', tmp, mode], env=env, check=True)


def run_worker(root, mode):
    import deep_gemm
    torch.cuda.set_device(0)
    deep_gemm.use_deterministic_algorithms(True)  # Use JIT kernels for both BF16 GEMMs.

    def gemm(n):
        a = torch.ones((128, 512), dtype=torch.bfloat16, device='cuda')
        b = torch.ones((n, 512), dtype=torch.bfloat16, device='cuda')
        d = a.new_empty((128, n))
        deep_gemm.bf16_gemm_nt(a, b, d, compiled_dims='nk')
        torch.testing.assert_close(d, torch.full_like(d, 512), rtol=0, atol=0)

    gemm(256)
    cache = root / 'cache'
    if mode == 'seed':
        first = set(cache.iterdir())
        gemm(512)
        assert set(cache.iterdir()) - first, 'second shape must use a distinct cache entry'
    else:
        # The second shape has never been requested by this worker. Force any
        # process-cache miss to leave evidence by rebuilding its disk entry.
        saved = root / 'saved'
        cache.rename(saved)
        gemm(512)
        if mode == 'preload':
            assert not cache.exists(), 'later GEMM rebuilt a kernel that should already be resident'
            saved.rename(cache)
        else:
            assert any(cache.glob('*/.committed')), 'lazy control did not exercise a disk-cache miss'


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        run_worker(Path(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
