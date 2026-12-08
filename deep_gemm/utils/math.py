import torch
from typing import Tuple


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def ceil_to_ue8m0(x: torch.Tensor):
    bits = x.abs().float().view(torch.int)
    exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float)


def pack_ue8m0_to_int(x: torch.Tensor):
    assert x.dtype == torch.float and x.size(-1) % 4 == 0
    x_int = x.contiguous().view(torch.int)
    assert (x_int >= 0).all() and (x_int & 0x7fffff == 0).all()
    return (x_int >> 23).to(torch.uint8).contiguous().view(torch.int)


def per_token_cast_to_fp8(x: torch.Tensor, use_ue8m0: bool, gran_k: int = 128,
                          use_packed_ue8m0: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    assert not use_packed_ue8m0 or use_ue8m0
    m, n = x.shape
    padded_n = align(n, gran_k)
    x_padded = torch.empty((m, padded_n), dtype=x.dtype, device=x.device).fill_(0)
    x_padded[:, :n] = x
    x_view = x_padded.view(m, padded_n // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).view(m, padded_n // gran_k).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_fp8 = (x_view * (1.0 / sf.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, padded_n)[:, :n].contiguous()
    if use_packed_ue8m0:
        # `pack_ue8m0_to_int` packs 4 ue8m0 bytes into one int32, so the scale count
        # must be a multiple of 4. Small head dims (e.g. 32 with gran_k=32 -> 1 scale)
        # pad with 1.0 (= 2^0, mantissa-zero so it satisfies the pack assert); the
        # padding scales cover no real elements and are never read by the kernel.
        num_sf = sf.size(-1)
        if num_sf % 4 != 0:
            pad = align(num_sf, 4) - num_sf
            sf = torch.nn.functional.pad(sf, (0, pad), value=1.0)
        return x_fp8, pack_ue8m0_to_int(sf)
    return x_fp8, sf


def per_channel_cast_to_fp8(x: torch.Tensor, use_ue8m0: bool, gran_k: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.size(0) % gran_k == 0
    m, n = x.shape
    x_view = x.view(-1, gran_k, n)
    x_amax = x_view.abs().float().amax(dim=1).view(-1, n).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    return (x_view * (1.0 / sf.unsqueeze(1))).to(torch.float8_e4m3fn).view(m, n), sf


def per_block_cast_to_fp8(x: torch.Tensor, use_ue8m0: bool, gran_k: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    x_padded = torch.zeros((align(m, gran_k), align(n, gran_k)), dtype=x.dtype, device=x.device)
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, gran_k, x_padded.size(1) // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x_view * (1.0 / sf)).to(torch.float8_e4m3fn)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(x_view.size(0), x_view.size(2))


def per_custom_dims_cast_to_fp8(x: torch.Tensor, dims: Tuple, use_ue8m0: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    excluded_dims = tuple([i for i in range(x.dim()) if i not in set(dims)])
    x_amax = x.abs().float().amax(dim=excluded_dims, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
    sf = sf.squeeze(dim=excluded_dims) if excluded_dims else sf
    return x_scaled, sf


def _quantize_to_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs()
    # {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    # midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    code = torch.zeros_like(x, dtype=torch.uint8)
    for boundary, round_up in zip(
        (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0),
        (False, True, False, True, False, True, False),
    ):
        code += (ax >= boundary if round_up else ax > boundary).to(torch.uint8)
    sign = (x < 0) & (code != 0)
    code = code | (sign.to(torch.uint8) << 3)
    return code.view(torch.int8)


def per_token_cast_to_fp4(x: torch.Tensor, use_ue8m0: bool, gran_k: int = 128,
                          use_packed_ue8m0: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    assert n % 2 == 0
    assert not use_packed_ue8m0 or use_ue8m0
    padded_n = align(n, gran_k)
    x_padded = torch.zeros((m, padded_n), dtype=x.dtype, device=x.device)
    x_padded[:, :n] = x
    x_view = x_padded.view(m, -1, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).clamp_min(1e-4)
    sf = x_amax / 6.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = x_view * (1.0 / sf.unsqueeze(2))
    codes = _quantize_to_fp4_e2m1(x_scaled).view(m, padded_n)  # int8, (m, padded_n)
    codes2 = codes.view(m, padded_n // 2, 2)
    packed = (codes2[:, :, 0] & 0x0F) | ((codes2[:, :, 1] & 0x0F) << 4)  # int8
    if use_packed_ue8m0:
        # `pack_ue8m0_to_int` packs 4 ue8m0 bytes into one int32, so the scale count
        # must be a multiple of 4. Small head dims (e.g. 64 with gran_k=32 -> 2 scales)
        # pad with 1.0 (= 2^0, mantissa-zero so it satisfies the pack assert); the
        # padding scales cover no real elements and are never read by the kernel.
        num_sf = sf.size(-1)
        if num_sf % 4 != 0:
            pad = align(num_sf, 4) - num_sf
            sf = torch.nn.functional.pad(sf, (0, pad), value=1.0)
        return packed[:, :n // 2].contiguous(), pack_ue8m0_to_int(sf)
    return packed[:, :n // 2].contiguous(), sf


def transpose_packed_fp4(a: torch.Tensor) -> torch.Tensor:
    assert a.dtype == torch.int8
    assert a.dim() == 2
    m, n2 = a.shape
    n = n2 * 2
    assert (m % 2) == 0
    lo = a & 0x0F
    hi = (a >> 4) & 0x0F
    codes = torch.empty((m, n), device=a.device, dtype=torch.int8)
    codes[:, 0::2], codes[:, 1::2] = lo, hi
    codes_t = codes.transpose(0, 1).contiguous()
    codes2 = codes_t.view(n, m // 2, 2)
    out = (codes2[:, :, 0] & 0x0F) | ((codes2[:, :, 1] & 0x0F) << 4)
    return out.contiguous()


def _dequantize_from_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    fp4_values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float)
    sign, value_idx = (x & 0x08) != 0, (x & 0x07).to(torch.int)
    value = fp4_values[value_idx]
    return torch.where(sign & (value_idx != 0), -value, value)


def unpack_ue8m0_from_int(packed_sf: torch.Tensor) -> torch.Tensor:
    return (packed_sf.contiguous().view(torch.uint8).to(torch.int) << 23).view(torch.float)


def _prepare_cast_back_sf(sf: torch.Tensor, m: int, n: int, gran_k: int,
                          use_packed_ue8m0: bool) -> torch.Tensor:
    num_groups = ceil_div(n, gran_k)
    if sf.dim() == 1:
        if use_packed_ue8m0:
            expected_packed_groups = ceil_div(num_groups, 4)
            if sf.size(0) != expected_packed_groups:
                raise ValueError(
                    f'Invalid 1-D packed scale shape {tuple(sf.shape)} for tensor {(m, n)} '
                    f'with gran_k={gran_k}; expected ({expected_packed_groups},)'
                )
            sf = sf.unsqueeze(0)
        else:
            is_per_key = sf.size(0) == m
            is_per_group = sf.size(0) == num_groups
            if is_per_key and is_per_group:
                if m == 1:
                    sf = sf.view(1, 1)
                else:
                    raise ValueError(
                        f'Ambiguous 1-D scale shape {tuple(sf.shape)} for tensor {(m, n)} '
                        f'with gran_k={gran_k}: matches both per-key ({m},) and per-group ({num_groups},); '
                        f'pass an explicit 2-D scale tensor'
                    )
            elif is_per_key:
                sf = sf.view(m, 1)
            elif is_per_group:
                sf = sf.view(1, num_groups)
            else:
                raise ValueError(
                    f'Invalid 1-D scale shape {tuple(sf.shape)} for tensor {(m, n)} with gran_k={gran_k}'
                )
    assert sf.dim() == 2, f'Expected 1-D or 2-D scale tensor, got shape {tuple(sf.shape)}'
    if use_packed_ue8m0:
        sf = unpack_ue8m0_from_int(sf)
    return sf


def _apply_cast_back_sf(x_float: torch.Tensor, sf: torch.Tensor, gran_k: int) -> torch.Tensor:
    if sf.size(1) == 1:
        return x_float * sf
    group_idx = torch.arange(x_float.size(1), device=x_float.device) // gran_k
    return x_float * sf[:, group_idx]


def cast_back_from_fp4(packed: torch.Tensor, sf: torch.Tensor, gran_k: int = 128,
                       use_packed_ue8m0: bool = False) -> torch.Tensor:
    m, n2 = packed.shape
    n = n2 * 2
    sf = _prepare_cast_back_sf(sf, m, n, gran_k, use_packed_ue8m0)
    unpacked = torch.zeros((m, n), dtype=torch.int8, device=packed.device)
    unpacked[:, ::2] = packed & 0x0F
    unpacked[:, 1::2] = (packed >> 4) & 0x0F
    x_dequantized = _dequantize_from_fp4_e2m1(unpacked)
    return _apply_cast_back_sf(x_dequantized, sf, gran_k)


def cast_back_from_fp8(x_fp8: torch.Tensor, sf: torch.Tensor, gran_k: int = 128,
                       use_packed_ue8m0: bool = False) -> torch.Tensor:
    m, n = x_fp8.shape
    sf = _prepare_cast_back_sf(sf, m, n, gran_k, use_packed_ue8m0)
    return _apply_cast_back_sf(x_fp8.float(), sf, gran_k)
