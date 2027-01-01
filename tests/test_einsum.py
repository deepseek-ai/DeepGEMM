import os
import random
import torch

import deep_gemm
from deep_gemm.testing import (
    JIT_DRY_RUN,
    bench_kineto,
    assert_bitwise_equal, assert_check, calc_diff, count_bytes,
    get_arch_major, test_filter
)
from deep_gemm.utils.math import (
    align, cast_back_from_fp8, ceil_div,
    per_block_cast_to_fp8, per_channel_cast_to_fp8, per_token_cast_to_fp8
)

from utils import (
    assert_direct_output_matches_fp32_accumulation,
    assert_stochastic_bf16_matches_fp32_accumulation,
    assert_stochastic_fp8_matches_fp32_accumulation,
)


def test_bmk_bnk_mn() -> None:
    print('Testing "bmk, bnk -> mn":')
    for s in (129, 4096, 8192):
        for m, n, k in [(128, 384, 128), (256, 256, 256), (384, 128, 384)]:
            for dtype in (torch.float, torch.bfloat16):
                a = torch.randn((s, m, k), dtype=torch.bfloat16, device='cuda')
                b = torch.randn((s, n, k), dtype=torch.bfloat16, device='cuda')
                d = torch.randn((m, n), dtype=dtype, device='cuda')
                c = d if dtype == torch.float else None

                # Test correctness
                ref_d = (c if dtype == torch.float else 0) + torch.bmm(a.float(), b.float().mT).sum(0)
                deep_gemm.einsum('bmk,bnk->mn', a, b, d, c=c)
                assert_check(calc_diff(d, ref_d) < 1e-5)

                t = bench_kineto(lambda: deep_gemm.einsum('bmk,bnk->mn', a, b, d, c=c), 'bmn_bnk_mn_gemm_impl', suppress_kineto_output=True)
                print(f' > Perf (b={s:4.0f}, {m=}, {n=}, {k=}, {"FP32" if dtype == torch.float else "BF16"}): ',
                    f'{t * 1e6:4.0f} us | '
                    f'{2 * s * m * n * k / t / 1e12:4.0f} TFLOPS | '
                    f'{(count_bytes(a, b) + (d.numel() * 4)) / 1e9 / t:4.0f} GB/s')
    print()


def test_bhr_hdr_bhd():
    print('Testing "bhr, hdr -> bhd":')
    for h, r, d in [(128, 512, 128), (8, 4096, 1024)]:
        for b in (4, 32, 128, 4096, 8192):
            x = torch.randn((b, h, r), device='cuda', dtype=torch.bfloat16)
            fy = torch.randn((h, d, r + 128), device='cuda', dtype=torch.bfloat16)
            y = fy[:, :, :r]
            ref_z = torch.einsum('bhr,hdr->bhd', x, y)

            times = []
            for use_cublaslt in (False, True):
                deep_gemm.use_deterministic_algorithms(not use_cublaslt)
                z = torch.empty((b, h, d), device='cuda', dtype=torch.bfloat16)
                deep_gemm.einsum('bhr,hdr->bhd', x, y, z)
                assert_check(calc_diff(z, ref_z) < 1e-10)
                launch = lambda output, accumulator: deep_gemm.einsum('bhr,hdr->bhd', x, y, output, c=accumulator)
                assert_direct_output_matches_fp32_accumulation(z, launch, f'{b=}, {h=}, {r=}, {d=}')
                if not use_cublaslt and get_arch_major() == 10:
                    deep_gemm.einsum('bhr,hdr->bhd', x, y, z, epilogue=deep_gemm.epilogue.BF16StochasticRounding())
                    assert_stochastic_bf16_matches_fp32_accumulation(z, launch, f'{b=}, {h=}, {r=}, {d=}')
                kernel_name = 'nvjet' if use_cublaslt else 'gemm'
                times.append(bench_kineto(lambda: deep_gemm.einsum('bhr,hdr->bhd', x, y, z), kernel_name, suppress_kineto_output=True))
            t, t_cublaslt = times
            print(f' > Perf ({b=:4.0f}, {h=}, {r=}, {d=}): ',
                  f'{t * 1e6:4.0f} us | '
                  f'{2 * b * h * r * d / t / 1e12:4.0f} TFLOPS | '
                  f'{count_bytes((x, y, z)) / t / 1e9:4.0f} GB/s | '
                  f'{t_cublaslt / t:4.2f} x')
    print()


def test_bhd_hdr_bhr():
    print('Testing "bhd, hdr -> bhr":')
    for h, r, d in [(128, 512, 128), (8, 4096, 1024)]:
        for b in (4, 32, 128, 4096, 8192):
            x = torch.randn((b, h, d), device='cuda', dtype=torch.bfloat16)
            fy = torch.randn((h, d, r + 128), device='cuda', dtype=torch.bfloat16)
            y = fy[:, :, :r]
            ref_z = torch.einsum('bhd,hdr->bhr', x, y)

            times = []
            for use_cublaslt in (False, True):
                deep_gemm.use_deterministic_algorithms(not use_cublaslt)
                z = torch.empty((b, h, r), device='cuda', dtype=torch.bfloat16)
                deep_gemm.einsum('bhd,hdr->bhr', x, y, z)
                assert_check(calc_diff(z, ref_z) < 1e-10)
                launch = lambda output, accumulator: deep_gemm.einsum('bhd,hdr->bhr', x, y, output, c=accumulator)
                assert_direct_output_matches_fp32_accumulation(z, launch, f'{b=}, {h=}, {r=}, {d=}')
                if not use_cublaslt and get_arch_major() == 10:
                    deep_gemm.einsum('bhd,hdr->bhr', x, y, z, epilogue=deep_gemm.epilogue.BF16StochasticRounding())
                    assert_stochastic_bf16_matches_fp32_accumulation(z, launch, f'{b=}, {h=}, {r=}, {d=}')
                kernel_name = 'nvjet' if use_cublaslt else 'gemm'
                times.append(bench_kineto(lambda: deep_gemm.einsum('bhd,hdr->bhr', x, y, z), kernel_name, suppress_kineto_output=True))

            t, t_cublaslt = times
            print(f' > Perf ({b=:4.0f}, {h=}, {r=}, {d=}): ',
                  f'{t * 1e6:4.0f} us | '
                  f'{2 * b * h * r * d / t / 1e12:4.0f} TFLOPS | '
                  f'{count_bytes((x, y, z)) / t / 1e9:4.0f} GB/s | '
                  f'{t_cublaslt / t:4.2f} x')
    print()


def test_bhd_bhr_hdr():
    print('Testing "bhd, bhr -> hdr":')
    for h, r, d in [(128, 512, 128), (8, 4096, 1024)]:
        for b in (4, 32, 128, 4096, 8192):
            x = torch.randn((b, h, d), device='cuda', dtype=torch.bfloat16)
            y = torch.randn((b, h, r), device='cuda', dtype=torch.bfloat16)
            z_0 = torch.randn((h, d, r), device='cuda', dtype=torch.float32) * 10
            ref_z = z_0 + torch.einsum('bhd,bhr->hdr', x.float(), y.float())

            z = z_0.clone()
            deep_gemm.einsum('bhd,bhr->hdr', x, y, z, z)
            assert_check(calc_diff(z, ref_z) < 1e-10)

            t = bench_kineto(lambda: deep_gemm.einsum('bhd,bhr->hdr', x, y, z, z), 'nvjet', suppress_kineto_output=True)
            print(f' > Perf ({b=:4.0f}, {h=}, {r=}, {d=}): ',
                  f'{t * 1e6:4.0f} us | '
                  f'{2 * b * h * r * d / t / 1e12:4.0f} TFLOPS | '
                  f'{count_bytes((x, y, z, z)) / t / 1e9:4.0f} GB/s')
    print()


def test_fp8_bhr_hdr_bhd(use_ue8m0: bool = True):
    print('Testing FP8 "bhr, hdr -> bhd":')
    deep_gemm.use_deterministic_algorithms(False)
    for h, r, d in [(8, 4096, 1024)]:
        for b in (4, 32, 128, 4096, 8192):
            x = torch.randn((b, h, r), device='cuda', dtype=torch.bfloat16)
            y = torch.randn((h, d, r), device='cuda', dtype=torch.bfloat16)
            ref_z = torch.einsum('bhr,hdr->bhd', x, y)

            x_fp8 = per_token_cast_to_fp8(x.view(-1, r), use_ue8m0=use_ue8m0)
            x_fp8 = x_fp8[0].view(b, h, r), x_fp8[1].view(b, h, ceil_div(r, 128))
            y_fp8 = (torch.empty_like(y, dtype=torch.float8_e4m3fn),
                     torch.empty((h, ceil_div(d, 128), ceil_div(r, 128)), device='cuda', dtype=torch.float))
            for i in range(h):
                y_fp8[0][i], y_fp8[1][i] = per_block_cast_to_fp8(y[i], use_ue8m0=use_ue8m0)
            z = torch.empty((b, h, d), device='cuda', dtype=torch.bfloat16)
            output_dtypes = (torch.bfloat16, torch.float8_e4m3fn) if get_arch_major() == 10 else (torch.bfloat16,)
            for output_dtype in output_dtypes:
                if output_dtype == torch.float8_e4m3fn:
                    output = torch.empty_like(z, dtype=output_dtype)
                    sfd = torch.empty_strided(
                        (b, ceil_div(h * d, 32 * 4)), (1, align(b, 4)), dtype=torch.int32, device='cuda')
                    count_cuda = torch.empty(1, device='cuda', dtype=torch.uint32)
                    d_bf16 = torch.empty_like(z)
                    deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, d_bf16)

                    # Random dot products have variance r; 2.576 sigma clips about 1%.
                    for clamp_value in (None, 2.576 * r ** 0.5):
                        expected = d_bf16 if clamp_value is None else d_bf16.clamp(-clamp_value, clamp_value)
                        ref_fp8, ref_sfd = per_token_cast_to_fp8(
                            expected.view(b, h * d), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
                        ref_count = 0 if clamp_value is None else (d_bf16.abs() > clamp_value).sum().item()
                        # The scalar output must overwrite its previous contents.
                        for clamped_count in (None, count_cuda):
                            epilogue = deep_gemm.epilogue.FP8CastWithClamp(
                                sfd=sfd, clamp_value=clamp_value, clamped_count=clamped_count)
                            if clamped_count is not None:
                                clamped_count.fill_(0xffffffff)
                            if clamp_value is None and clamped_count is None:
                                deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, (output, sfd))
                            else:
                                deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, output, epilogue=epilogue)
                            if clamped_count is not None:
                                assert_check(clamped_count.item() == ref_count, f'{b=}, {clamp_value=}: count')
                            assert_check(torch.equal(output.view(b, h * d), ref_fp8), f'{b=}, {clamp_value=}: FP8')
                            assert_check(torch.equal(sfd.contiguous(), ref_sfd), f'{b=}, {clamp_value=}: SF')
                        if clamp_value is None:
                            restored_output = cast_back_from_fp8(
                                output.view(b, h * d), sfd.contiguous(), gran_k=32, use_packed_ue8m0=True)
                            diff = calc_diff(restored_output, ref_z.reshape(b, h * d))

                    # Test FP8 stochastic rounding
                    deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, output,
                                         epilogue=deep_gemm.epilogue.FP8StochasticRounding(sfd))
                    assert_stochastic_fp8_matches_fp32_accumulation(
                        output, sfd, lambda out: deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, out),
                        f'FP8 stochastic rounding, {b=}, {h=}, {r=}, {d=}', rows_are_batch_major=False)

                    if b == 4096 and not JIT_DRY_RUN and os.getenv('CUDA_LAUNCH_BLOCKING') != '1' and os.getenv('PYTORCH_NO_CUDA_MEMORY_CACHING') != '1':
                        # Graphs captured on one fresh stream each own their ready word and replay concurrently.
                        capture_stream = torch.cuda.Stream()
                        graph_cases = []
                        for clamp_sigma in (2.2, 2.8):
                            cv = clamp_sigma * r ** 0.5
                            g_out = torch.empty_like(output)
                            g_sfd = torch.empty_strided(sfd.shape, sfd.stride(), dtype=sfd.dtype, device='cuda')
                            g_cnt = torch.full((1,), 0xffffffff, device='cuda', dtype=torch.uint32)
                            expected = d_bf16.clamp(-cv, cv)
                            ref_fp8, ref_sfd = per_token_cast_to_fp8(
                                expected.view(b, h * d), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
                            ref_cnt = (d_bf16.abs() > cv).sum().item()
                            epilogue = deep_gemm.epilogue.FP8CastWithClamp(
                                sfd=g_sfd, clamp_value=cv, clamped_count=g_cnt)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, stream=capture_stream):
                                deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, g_out, epilogue=epilogue)
                            graph_cases.append((graph, epilogue, g_out, g_sfd, g_cnt, ref_fp8, ref_sfd, ref_cnt))
                        torch.cuda.synchronize()
                        replay_streams = (torch.cuda.Stream(), torch.cuda.Stream())
                        for _ in range(20):
                            for (_, _, _, _, g_cnt, _, _, _), replay_stream in zip(graph_cases, replay_streams):
                                with torch.cuda.stream(replay_stream):
                                    g_cnt.fill_(0xffffffff)
                            for (graph, _, _, _, _, _, _, _), replay_stream in zip(graph_cases, replay_streams):
                                with torch.cuda.stream(replay_stream):
                                    graph.replay()
                            for replay_stream in replay_streams:
                                replay_stream.synchronize()
                        for case_idx, (_, _, g_out, g_sfd, g_cnt, ref_fp8, ref_sfd, ref_cnt) in enumerate(graph_cases):
                            assert_check(g_cnt.item() == ref_cnt, f'Shared capture stream {case_idx}: count')
                            assert_bitwise_equal(g_out.view(b, h * d), ref_fp8, f'Shared capture stream {case_idx}: FP8')
                            assert_bitwise_equal(g_sfd.contiguous(), ref_sfd, f'Shared capture stream {case_idx}: SF')
                else:
                    output = z
                    deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, output)
                    diff = calc_diff(output, ref_z)

                    if get_arch_major() == 10:
                        def launch_accumulated(out, acc):
                            assert out is acc
                            tmp = torch.zeros((h, b, d), device='cuda', dtype=torch.float).permute(1, 0, 2)
                            deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, tmp, c=tmp)
                            out.copy_(tmp)
                        z_sr = torch.empty_like(z)
                        deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, z_sr,
                                             epilogue=deep_gemm.epilogue.BF16StochasticRounding())
                        assert_stochastic_bf16_matches_fp32_accumulation(
                            z_sr, launch_accumulated, f'{b=}, {h=}, {r=}, {d=}')
                assert_check(diff < (2e-3 if output_dtype == torch.float8_e4m3fn else 1e-3),
                             f'{b=}, {h=}, {r=}, {d=}, {output_dtype=}, {diff=:.5f}')

            t = bench_kineto(lambda: deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, z), 'gemm_', suppress_kineto_output=True)
            t_cublaslt = bench_kineto(lambda: deep_gemm.einsum('bhr,hdr->bhd', x, y, z), 'nvjet', suppress_kineto_output=True)
            print(f' > Perf ({b=:4.0f}, {h=}, {r=}, {d=}): ',
                  f'{t * 1e6:4.0f} us | '
                  f'{2 * b * h * r * d / t / 1e12:4.0f} TFLOPS | '
                  f'{count_bytes((x_fp8, y_fp8, z)) / t / 1e9:4.0f} GB/s | '
                  f'{t_cublaslt / t:4.2f} x')
    print()


@test_filter(lambda: get_arch_major() >= 10)
def test_fp8_bhd_hdr_bhr(use_ue8m0: bool = True):
    deep_gemm.use_deterministic_algorithms(False)
    print('Testing FP8 "bhd, hdr -> bhr":')
    for h, r, d in [(8, 4096, 1024)]:
        for b in (4, 32, 128, 4096, 8192):
            x = torch.randn((b, h, d), device='cuda', dtype=torch.bfloat16)
            y = torch.randn((h, d, r), device='cuda', dtype=torch.bfloat16)
            ref_z = torch.einsum('bhd,hdr->bhr', x, y)

            x_fp8 = per_token_cast_to_fp8(x.view(-1, d), use_ue8m0=use_ue8m0)
            x_fp8 = x_fp8[0].view(b, h, d), x_fp8[1].view(b, h, ceil_div(d, 128))
            y_fp8 = (torch.empty_like(y, dtype=torch.float8_e4m3fn),
                     torch.empty((h, ceil_div(d, 128), ceil_div(r, 128)), device='cuda', dtype=torch.float))
            for i in range(h):
                y_fp8[0][i], y_fp8[1][i] = per_block_cast_to_fp8(y[i], use_ue8m0=use_ue8m0)
            z = torch.empty((b, h, r), device='cuda', dtype=torch.bfloat16)

            deep_gemm.fp8_einsum('bhd,hdr->bhr', x_fp8, y_fp8, z)
            assert_check(calc_diff(z, ref_z) < 1e-3)

            def launch_accumulated(out, acc):
                assert out is acc
                tmp = torch.zeros((h, b, r), device='cuda', dtype=torch.float).permute(1, 0, 2)
                deep_gemm.fp8_einsum('bhd,hdr->bhr', x_fp8, y_fp8, tmp, c=tmp)
                out.copy_(tmp)
            z_sr = torch.empty_like(z)
            deep_gemm.fp8_einsum('bhd,hdr->bhr', x_fp8, y_fp8, z_sr,
                                 epilogue=deep_gemm.epilogue.BF16StochasticRounding())
            assert_stochastic_bf16_matches_fp32_accumulation(
                z_sr, launch_accumulated, f'{b=}, {h=}, {r=}, {d=}')

            t = bench_kineto(lambda: deep_gemm.fp8_einsum('bhd,hdr->bhr', x_fp8, y_fp8, z), 'gemm_', suppress_kineto_output=True)
            t_cublaslt = bench_kineto(lambda: deep_gemm.einsum('bhd,hdr->bhr', x, y, z), 'nvjet', suppress_kineto_output=True)
            print(f' > Perf ({b=:4.0f}, {h=}, {r=}, {d=}): ',
                  f'{t * 1e6:4.0f} us | '
                  f'{2 * b * h * r * d / t / 1e12:4.0f} TFLOPS | '
                  f'{count_bytes((x_fp8, y_fp8, z)) / t / 1e9:4.0f} GB/s | '
                  f'{t_cublaslt / t:4.2f} x')
    print()


@test_filter(lambda: get_arch_major() >= 10)
def test_fp8_bhd_bhr_hdr(use_ue8m0: bool = True):
    print('Testing FP8 "bhd, bhr -> hdr":')
    for h, r, d in [(8, 4096, 1024)]:
        for b in (4096, 8192):
            x = torch.randn((b, h, d), device='cuda', dtype=torch.bfloat16)
            y = torch.randn((b, h, r), device='cuda', dtype=torch.bfloat16)
            z_0 = torch.randn((h, d, r), device='cuda', dtype=torch.float32) * 10
            ref_z = z_0 + torch.einsum('bhd,bhr->hdr', x, y)

            x_fp8 = per_channel_cast_to_fp8(x.view(b, -1), use_ue8m0=use_ue8m0)
            y_fp8 = per_channel_cast_to_fp8(y.view(b, -1), use_ue8m0=use_ue8m0)
            x_fp8 = (x_fp8[0].view(b, h, d), x_fp8[1].view(ceil_div(b, 128), h, d))
            y_fp8 = (y_fp8[0].view(b, h, r), y_fp8[1].view(ceil_div(b, 128), h, r))
            z = z_0.clone()
            deep_gemm.fp8_einsum('bhd,bhr->hdr', x_fp8, y_fp8, z, c=z, recipe=(1, 1, 128))
            assert_check(calc_diff(z, ref_z) < 1e-3)

            t = bench_kineto(lambda: deep_gemm.fp8_einsum('bhd,bhr->hdr', x_fp8, y_fp8, z, c=z, recipe=(1, 1, 128)), 'gemm_', suppress_kineto_output=True)
            print(f' > Perf ({b=:4.0f}, {h=}, {r=}, {d=}): ',
                  f'{t * 1e6:4.0f} us | '
                  f'{2 * b * h * r * d / t / 1e12:4.0f} TFLOPS | '
                  f'{count_bytes((x_fp8, y_fp8, z, z)) / t / 1e9:4.0f} GB/s')
    print()


if __name__ == '__main__':
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    test_bmk_bnk_mn()
    test_bhr_hdr_bhd()
    test_bhd_hdr_bhr()
    test_bhd_bhr_hdr()

    test_fp8_bhr_hdr_bhd()
    test_fp8_bhd_hdr_bhr()
    test_fp8_bhd_bhr_hdr()
