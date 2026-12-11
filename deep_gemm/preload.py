import json
import re
from pathlib import Path
from typing import Iterable, Optional

from . import _C


def preload_cached_kernels(entries: Optional[Iterable[str]] = None) -> int:
    """Load cached kernels on the current device and return the number newly loaded.

    Call once per worker after selecting its CUDA device. By default, scan the
    configured cache roots. Pass cache entry names (tag.digest) to limit the scan.
    """
    name_pattern = re.compile(r'[A-Za-z0-9_]+\.[0-9a-f]{32}')
    if isinstance(entries, str):
        entries = [entries]
    requested = None if entries is None else set(entries)
    if requested is not None:
        for name in requested:
            if not name_pattern.fullmatch(name):
                raise ValueError(f'Invalid DeepGEMM cache entry name: {name!r}')
        if not requested:
            return 0

    roots, prefixes, signature, compiler, arch, specific_arch = _C._preload_cache_info()
    seen = set()
    loaded = 0
    for root in roots:
        cache = Path(root) / 'cache'
        if not cache.is_dir():
            continue
        names = (p.name for p in cache.iterdir()) if requested is None else requested - seen
        for name in names:
            entry = cache / name
            if name in seen or not name_pattern.fullmatch(name) or not (entry / '.committed').is_file():
                continue
            seen.add(name)  # DeepJIT looks up committed entries in root order.
            if (entry / 'kernel.cubin').is_file():
                with (entry / 'meta.json').open() as f:
                    meta = json.load(f)
                config = meta['config']
                if (config['include_prefixes'] == prefixes and config['extra_signature'] == signature
                        and meta['compiler_info']['version'] == compiler
                        and meta['compiler_options']['arch'] in (arch, specific_arch)):
                    loaded += _C._preload_cached_kernel(entry)
                    continue
            if requested is not None:
                raise ValueError(f'Incompatible DeepGEMM cache entry: {entry}')
    if requested is not None and requested - seen:
        raise FileNotFoundError(f'Missing DeepGEMM cache entries: {sorted(requested - seen)}')
    return loaded
