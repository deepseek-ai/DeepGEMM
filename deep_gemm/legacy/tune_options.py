from triton import Config
from .._C import get_mk_alignment_for_contiguous_layout


def get_config_smem_size(config: Config, elem_bytes: int = 2):
    # NOTES: FP8 kernels will not use Triton, so by default we assume BF16 kernels
    return (config.kwargs['BLOCK_SIZE_M'] + config.kwargs['BLOCK_SIZE_N']) * config.kwargs['BLOCK_SIZE_K'] * elem_bytes * config.num_stages


_gemm_configs = [
    Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
    Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=8),
    Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
    Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=8),
    Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
    Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=8),
    Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=2, num_warps=4),
    Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
    Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
]

# NOTES: we only consider A100 shared memory sizes here, as legacy kernels are only used for Ampere
_gemm_configs = list(filter(lambda x: get_config_smem_size(x) <= 166912, _gemm_configs))

get_m_grouped_gemm_configs = lambda: list(_gemm_configs)
get_k_grouped_gemm_configs = lambda: list(_gemm_configs)


def prune_m_grouped_gemm_configs(configs, named_args, **kwargs):
    mk_alignment = kwargs.get('MK_ALIGNMENT', named_args.get('MK_ALIGNMENT'))
    pruned = [cfg for cfg in configs if mk_alignment % cfg.kwargs['BLOCK_SIZE_M'] == 0]
    if not pruned:
        raise ValueError(f'No legacy Triton M-grouped GEMM config supports mk_alignment={mk_alignment}')
    return pruned


def prune_k_grouped_gemm_configs(configs, named_args, **kwargs):
    mk_alignment = kwargs.get('MK_ALIGNMENT', named_args.get('MK_ALIGNMENT'))
    pruned = [cfg for cfg in configs if mk_alignment % cfg.kwargs['BLOCK_SIZE_K'] == 0]
    if not pruned:
        raise ValueError(f'No legacy Triton K-grouped GEMM config supports mk_alignment={mk_alignment}')
    return pruned
