import torch

from deep_gemm.utils.math import cast_back_from_fp4, pack_ue8m0_to_int


def test_cast_back_from_fp4(device='cpu'):
    magnitudes = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=device)
    packed = torch.arange(256, device=device).byte().repeat(2, 1)
    # Include unaligned tails and an odd number of scale groups, padded to four.
    for width, gran_k in [(256, 32), (67, 32), (17, 128), (256, 128)]:
        raw = packed[:, :width]
        codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(1)
        values = magnitudes[(codes & 7).long()]
        values = torch.where(codes > 8, -values, values)
        groups = (width * 2 + gran_k - 1) // gran_k
        scales = torch.arange(2 * groups, device=device).view(2, groups).float().exp2()
        ref = values * scales.repeat_interleave(gran_k, dim=1)[:, :2 * width]
        padded = torch.nn.functional.pad(scales, (0, -groups % 4), value=1.)
        for sf, packed_sf in [(scales, False), (pack_ue8m0_to_int(padded), True)]:
            for data in (raw, raw.view(torch.int8)):
                out = cast_back_from_fp4(data, sf, gran_k, packed_sf)
                assert torch.equal(out.view(torch.int32), ref.view(torch.int32))


if __name__ == '__main__':
    test_cast_back_from_fp4()
    if torch.cuda.is_available():
        test_cast_back_from_fp4('cuda')
