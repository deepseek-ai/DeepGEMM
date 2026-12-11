import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import deep_gemm


class TestPreload(unittest.TestCase):
    def test_entry_selection(self):
        key = 'gemm.' + 'a' * 32
        other = 'gemm.' + 'b' * 32
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / name for name in ('first', 'second')]
            info = (roots, ['deep_gemm/'], 'cutlass-test', 'nvcc-test', '100f', '100a')
            for root in roots:
                for name, arch in ((key, '100a'), (other, '90a')):
                    entry = root / 'cache' / name
                    entry.mkdir(parents=True)
                    (entry / '.committed').touch()
                    (entry / 'kernel.cubin').touch()
                    (entry / 'meta.json').write_text(json.dumps({
                        'config': {'include_prefixes': info[1], 'extra_signature': info[2]},
                        'compiler_info': {'version': info[3]},
                        'compiler_options': {'arch': arch},
                    }))
            # An unpublished, incomplete entry should be invisible to both modes.
            pending = 'gemm.' + 'c' * 32
            (roots[0] / 'cache' / pending).mkdir()
            with patch.object(deep_gemm._C, '_preload_cache_info', return_value=info), \
                 patch.object(deep_gemm._C, '_preload_cached_kernel', return_value=True) as load:
                self.assertEqual(deep_gemm.preload_cached_kernels(), 1)
                load.assert_called_once_with(roots[0] / 'cache' / key)
                with self.assertRaises(ValueError):
                    deep_gemm.preload_cached_kernels([other])
                with self.assertRaises(FileNotFoundError):
                    deep_gemm.preload_cached_kernels([pending])
                with self.assertRaises(ValueError):
                    deep_gemm.preload_cached_kernels(['../' + key])
                (roots[0] / 'cache' / key / '.committed').unlink()
                self.assertEqual(deep_gemm.preload_cached_kernels([key, key]), 1)
                load.assert_called_with(roots[1] / 'cache' / key)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10),
                         'requires SM90 or SM100')
    def test_gemm_reuses_preloaded_kernel(self):
        worker = """
import sys
from pathlib import Path
import torch
torch.cuda.set_device(0)
import deep_gemm
deep_gemm.use_deterministic_algorithms(True)  # Use the JIT kernel for BF16 GEMM.
root = Path(sys.argv[1])
mode = sys.argv[2]
if mode != 'seed':
    names = [p.name for p in (root / 'cache').iterdir()]
    assert names
    count = deep_gemm.preload_cached_kernels(names)
    assert count == (len(names) if mode == 'explicit' else 0), (mode, count, names)
    assert deep_gemm.preload_cached_kernels() == 0
    (root / 'cache').rename(root / 'saved')
a = torch.ones((128, 512), dtype=torch.bfloat16, device='cuda')
b = torch.ones((256, 512), dtype=torch.bfloat16, device='cuda')
d = a.new_empty((128, 256))
deep_gemm.bf16_gemm_nt(a, b, d)
assert torch.equal(d, torch.full_like(d, 512))
if mode != 'seed':
    assert not (root / 'cache').exists(), 'GEMM missed the process cache and rebuilt the kernel'
    (root / 'saved').rename(root / 'cache')
"""
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ('seed', 'explicit', 'import'):
                env = dict(os.environ, DG_JIT_CACHE_DIR=tmp, DG_JIT_PRELOAD=str(int(mode == 'import')))
                subprocess.run([sys.executable, '-c', worker, tmp, mode], env=env, check=True)


if __name__ == '__main__':
    unittest.main()
