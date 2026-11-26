"""Checks for pneuma_sandbox.unet."""

import pytest
import torch
from torch import nn

from pneuma_sandbox.unet import UNet


@pytest.fixture
def model():
    torch.manual_seed(0)
    return UNet()


def test_output_has_the_input_size(model):
    x = torch.randn(4, 1, 128, 128)
    assert model(x).shape == (4, 1, 128, 128)


def test_size_not_divisible_by_8_raises(model):
    with pytest.raises(ValueError):
        model(torch.randn(1, 1, 100, 100))


def test_weight_count_matches_the_hand_count(model):
    # Worked out from the design before the code was written (base 32, depth 3):
    #   3x3 conv, no bias: 9 * c_in * c_out     InstanceNorm: 2 * c
    #   encoder stages 1->32, 32->64, 64->128, 128->256:            1,172,640
    #   decoder: 2x2 transposed conv (4 * c_in * c_out + c_out bias)
    #            + stage(2c -> c), for c = 128, 64, 32:               753,760
    #   head: 1x1 conv 32 -> 1 with bias:                                  33
    assert sum(p.numel() for p in model.parameters()) == 1_926_433


def input_gradient(model, cy=64, cx=64):
    """|d output[cy, cx] / d input| for every input pixel: how much each pixel moves that output."""
    torch.manual_seed(1)
    x = torch.randn(1, 1, 128, 128, requires_grad=True)
    model(x)[0, 0, cy, cx].backward()
    return x.grad[0, 0].abs()


def without_norms(model):
    for m in model.modules():
        for name, child in m.named_children():
            if isinstance(child, nn.InstanceNorm2d):
                setattr(m, name, nn.Identity())
    return model


def test_receptive_field_of_the_conv_wiring(model):
    # With the norms off, only the convolutions connect pixels, so the output pixel at
    # (64, 64) must ignore everything outside a fixed window. The hand count gives an upper
    # bound of 75 px; the measured window is 71 px and off-centre (39 px before the pixel,
    # 31 after) because stride-2 layers round positions down.
    g = input_gradient(without_norms(model))
    rows, cols = torch.nonzero(g.sum(dim=1)).flatten(), torch.nonzero(g.sum(dim=0)).flatten()
    assert (rows.min().item(), rows.max().item()) == (25, 95)
    assert (cols.min().item(), cols.max().item()) == (25, 95)


def test_instance_norm_leak_stays_small(model):
    # InstanceNorm averages over the whole image, so with it on, every input pixel has some
    # influence on every output. Intended, but it must stay weak outside the conv window.
    g = input_gradient(model)
    inside = torch.zeros_like(g, dtype=torch.bool)
    inside[25:96, 25:96] = True
    assert (g[~inside] > 0).all()                        # the leak exists...
    assert g[~inside].max() < 0.05 * g[inside].max()     # ...but is under 5% of the peak


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_mac_gpu_matches_cpu(model):
    x = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        cpu = model(x)
        gpu = model.to("mps")(x.to("mps")).cpu()
    torch.testing.assert_close(gpu, cpu, atol=1e-4, rtol=1e-4)
