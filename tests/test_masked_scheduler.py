import torch

import deep_gemm
from deep_gemm.testing import assert_check, get_arch_major


def test_masked_scheduler_replay() -> None:
    if get_arch_major() != 9:
        return

    # Integer-valued operands let us check every valid element exactly, including
    # after a replay changes the mask without changing the captured launch.
    m, n, k = 256, 512, 256
    for groups in (32, 64, 65, 128):
        a = torch.randint(-1, 2, (groups, m, k), dtype=torch.bfloat16, device='cuda')
        b = torch.randint(-1, 2, (groups, n, k), dtype=torch.bfloat16, device='cuda')
        ref = torch.bmm(a, b.mT)
        d = torch.empty_like(ref)
        # A contiguous view need not have a vector-aligned starting address.
        counts = torch.zeros(groups + 1, dtype=torch.int, device='cuda')[1:]
        rows = torch.arange(m, device='cuda')[None, :]
        ids = torch.arange(groups, device='cuda', dtype=torch.int)
        masks = [torch.full_like(ids, m), torch.zeros_like(ids),
                 torch.where(ids == groups - 1, m - 1, 0), (ids * 47 + 1) % (m + 1)]
        if groups > 64:
            # The CTA can jump over an entirely empty window, with repeated
            # inclusive ends on both sides of each boundary.
            masks.append(torch.where((ids == 31) | (ids == 64), 129, 0))

        for fp8 in (False, True):
            if fp8:
                sf_a = torch.ones((groups, k // 128, m), device='cuda').mT
                sf_b = torch.ones((groups, n // 128, k // 128), device='cuda')
                args = ((a.to(torch.float8_e4m3fn), sf_a), (b.to(torch.float8_e4m3fn), sf_b))
                gemm = deep_gemm.m_grouped_fp8_gemm_nt_masked
            else:
                args = (a, b)
                gemm = deep_gemm.m_grouped_bf16_gemm_nt_masked

            gemm(*args, d, counts, 8)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gemm(*args, d, counts, 8)
            for mask in masks:
                counts.copy_(mask)
                d.fill_(float('nan'))
                graph.replay()
                valid = rows < counts[:, None]
                assert_check(torch.equal(d[valid], ref[valid]), f'{groups=}, {fp8=}')
                assert_check(d[counts == 0].isnan().all().item(), 'Empty groups must not be scheduled')


if __name__ == '__main__':
    torch.manual_seed(42)
    test_masked_scheduler_replay()
