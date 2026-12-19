import torch
import random

import deep_gemm
from deep_gemm.testing import (
    bench_kineto,
    calc_diff, count_bytes
)
from generators import (
    enumerate_m_grouped_contiguous, enumerate_k_grouped_contiguous,
    generate_m_grouped_contiguous, generate_k_grouped_contiguous,
)

def test_m_grouped_gemm_contiguous_tl() -> None:    
    print('Testing m-grouped contiguous Triton GEMM:')
    for _, _, num_groups, expected_m_per_group, n, k, major_a, major_b, _, _ in enumerate_m_grouped_contiguous(torch.bfloat16):
        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'

        for expand in (False, True):
            for test_alias in (False, True):
                m, a, b, m_indices, d, ref_d, _ = generate_m_grouped_contiguous(num_groups, expected_m_per_group, n, k, major_a, major_b, use_bf16=True)
                func_name = f"{'a_fused_' if expand else ''}m_grouped_bf16_gemm_{major_opt.lower() if test_alias else 'nt'}_contiguous_tl"
                if test_alias:
                    assert major_a.is_k_major()
                    b = b if major_b.is_k_major() else b.mT
                    assert a[0].is_contiguous() and b[0].is_contiguous()
                if expand:
                    m_row_indices = torch.arange(0, m, dtype=torch.int32, device='cuda')
                    getattr(deep_gemm.legacy, func_name)(a, b, d, (m_indices, m_row_indices))
                else:
                    getattr(deep_gemm.legacy, func_name)(a, b, d, m_indices)
                d = torch.where((m_indices == -1).unsqueeze(1), torch.zeros_like(d), d)
                diff = calc_diff(d, ref_d)
                assert diff < 0.001, f'{m=}, {n=}, {k=}, {major_opt}, {diff:.5f}, alias={test_alias}'
        m, a, b, m_indices, d, ref_d, _ = generate_m_grouped_contiguous(num_groups, expected_m_per_group, n, k, major_a, major_b, use_bf16=True)

        # noinspection PyShadowingNames
        def test_func():
            deep_gemm.legacy.m_grouped_bf16_gemm_nt_contiguous_tl(a, b, d, m_indices)

        t = bench_kineto(test_func, 'm_grouped_bf16_gemm_contiguous_tl_impl', suppress_kineto_output=True)
        print(f' > Perf ({num_groups=}, m={m:5}, n={n:5}, k={k:5}, layout={major_opt}): '
              f'{t * 1e6:4.0f} us | '
              f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{count_bytes(a, b, d) / 1e9 / t:4.0f} GB/s')
    print()


def test_k_grouped_gemm_contiguous_tl() -> None:    
    print('Testing k-grouped contiguous Triton GEMM:')
    for num_groups, m, n, major_a, major_b, _, aligned_ks_cpu, expected_k_per_group, _, k_alignment, use_psum_layout, accumulate, out_dtype in \
            enumerate_k_grouped_contiguous(torch.bfloat16):
        # Legacy Triton kernels do not mask per-group K tails inside the BLOCK_SIZE_K loop.
        if use_psum_layout or k_alignment != 128 or not accumulate or out_dtype != torch.float:
            continue

        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'

        for fused_operand in ('a', 'b'):
            k, a, b, c, d, ref_d, _, _ = generate_k_grouped_contiguous(num_groups, m, n, major_a, major_b, aligned_ks_cpu, use_ue8m0=False, use_bf16=True)
            func_name = f"{fused_operand}_fused_k_grouped_bf16_gemm_{major_opt.lower()}_contiguous_tl"
            k_indices = torch.arange(0, k, dtype=torch.int32, device='cuda')
            k_start = torch.empty(len(aligned_ks_cpu), dtype=torch.int32, device='cuda')
            k_end = torch.empty(len(aligned_ks_cpu), dtype=torch.int32, device='cuda')
            for i, group_k in enumerate(aligned_ks_cpu):
                k_start[i] = k_end[i-1] if i > 0 else 0
                k_end[i] = k_start[i] + group_k
            getattr(deep_gemm.legacy, func_name)(a, b, c, (k_indices, k_start, k_end), True)
            diff = calc_diff(c, ref_d)
            assert diff < 0.001, f'{m=}, {n=}, {k=}, {major_opt}, {diff:.5f}'
        k, a, b, c, d, ref_d, _, _ = generate_k_grouped_contiguous(num_groups, m, n, major_a, major_b, aligned_ks_cpu, use_ue8m0=False, use_bf16=True)

        # noinspection PyShadowingNames
        def test_func():
            deep_gemm.legacy.b_fused_k_grouped_bf16_gemm_tn_contiguous_tl(a, b, c, (k_indices, k_start, k_end), True)

        t = bench_kineto(test_func, 'b_fused_k_grouped_bf16_gemm_contiguous_tl_impl', suppress_kineto_output=True)
        print(f' > Perf ({num_groups=}, m={m:5}, n={n:5}, k={k:5}, layout={major_opt}): '
              f'{t * 1e6:4.0f} us | '
              f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{count_bytes(a, b, d) / 1e9 / t:4.0f} GB/s')
    print()


def test_dynamic_mk_alignment_tl() -> None:
    print('Testing legacy Triton grouped GEMM with dynamic mk_alignment (128 -> 64 -> 128):')
    orig_align = deep_gemm.get_mk_alignment_for_contiguous_layout()
    try:
        for align in (128, 64, 128):
            deep_gemm.set_mk_alignment_for_contiguous_layout(align)
            # M-grouped: 2 groups of `align` tokens with distinct experts
            m, n, k = 2 * align, 256, 256
            a = torch.randn((m, k), dtype=torch.bfloat16, device='cuda')
            b = torch.randn((2, n, k), dtype=torch.bfloat16, device='cuda')
            m_indices = torch.cat([
                torch.zeros(align, dtype=torch.int32, device='cuda'),
                torch.ones(align, dtype=torch.int32, device='cuda'),
            ])
            ref_m = torch.cat([
                (a[:align].float() @ b[0].float().T).to(torch.bfloat16),
                (a[align:].float() @ b[1].float().T).to(torch.bfloat16),
            ], dim=0)

            d = torch.empty_like(ref_m)
            deep_gemm.legacy.m_grouped_bf16_gemm_nt_contiguous_tl(a, b, d, m_indices)
            diff = calc_diff(d, ref_m)
            assert diff < 0.001, f'm_grouped {align=}, {diff:.5f}'

            d_fused = torch.empty_like(ref_m)
            m_row_indices = torch.arange(0, m, dtype=torch.int32, device='cuda')
            deep_gemm.legacy.a_fused_m_grouped_bf16_gemm_nt_contiguous_tl(a, b, d_fused, (m_indices, m_row_indices))
            diff = calc_diff(d_fused, ref_m)
            assert diff < 0.001, f'a_fused_m_grouped {align=}, {diff:.5f}'

            # K-grouped: 2 groups of `align` K each
            m_k, n_k, k_total = 128, 128, 2 * align
            a_k = torch.randn((k_total, m_k), dtype=torch.bfloat16, device='cuda')
            b_k = torch.randn((k_total, n_k), dtype=torch.bfloat16, device='cuda')
            k_indices = torch.arange(0, k_total, dtype=torch.int32, device='cuda')
            k_start = torch.tensor([0, align], dtype=torch.int32, device='cuda')
            k_end = torch.tensor([align, k_total], dtype=torch.int32, device='cuda')
            ref_k = torch.stack([
                a_k[:align].float().T @ b_k[:align].float(),
                a_k[align:].float().T @ b_k[align:].float(),
            ], dim=0)

            for func_name in (
                'a_fused_k_grouped_bf16_gemm_tn_contiguous_tl',
                'b_fused_k_grouped_bf16_gemm_tn_contiguous_tl',
            ):
                d_k = torch.zeros((2, m_k, n_k), dtype=torch.float32, device='cuda')
                getattr(deep_gemm.legacy, func_name)(a_k, b_k, d_k, (k_indices, k_start, k_end), False)
                diff = calc_diff(d_k, ref_k)
                assert diff < 0.001, f'{func_name} {align=}, {diff:.5f}'
    finally:
        deep_gemm.set_mk_alignment_for_contiguous_layout(orig_align)
    print()


if __name__ == '__main__':
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    test_m_grouped_gemm_contiguous_tl()
    test_k_grouped_gemm_contiguous_tl()
    test_dynamic_mk_alignment_tl()
