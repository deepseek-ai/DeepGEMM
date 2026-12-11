import json
import re
from pathlib import Path


def compatible_entries(roots, prefixes, signature, compiler, arches):
    """Yield committed CUDA entries in the same root order as a normal lookup."""
    name_pattern = re.compile(r'[A-Za-z0-9_]+\.[0-9a-f]{32}')
    seen = set()
    for root in roots:
        cache = Path(root) / 'cache'
        if not cache.is_dir():
            continue
        for entry in cache.iterdir():
            if entry.name in seen or not name_pattern.fullmatch(entry.name) or not (entry / '.committed').is_file():
                continue
            seen.add(entry.name)
            if not (entry / 'kernel.cubin').is_file():
                continue
            with (entry / 'meta.json').open() as f:
                meta = json.load(f)
            config = meta['config']
            if (config['include_prefixes'] == prefixes and config['extra_signature'] == signature
                    and meta['compiler_info']['version'] == compiler and meta['compiler_options']['arch'] in arches):
                yield entry
