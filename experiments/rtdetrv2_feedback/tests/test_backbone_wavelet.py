import pytest
import torch

from src.nn.backbone.presnet import PResNet


def test_haar_subbands_match_known_pixels_and_reconstruct_odd_features():
    from src.nn.backbone.adaptive_wavelet import haar_merge, haar_split

    pixels = torch.tensor([[[[1., 2.], [3., 4.]]]])
    bands, size = haar_split(pixels)
    torch.testing.assert_close(bands.flatten(), torch.tensor([5., -1., -2., 0.]))
    torch.testing.assert_close(haar_merge(bands, size), pixels)
    x = torch.randn(2, 3, 7, 11, requires_grad=True)
    bands, size = haar_split(x)
    recovered = haar_merge(bands, size)
    torch.testing.assert_close(recovered, x, atol=3e-7, rtol=1e-5)
    recovered.square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_wavelet_branch_starts_as_identity_then_updates_all_subbranches():
    from src.nn.backbone.adaptive_wavelet import AdaptiveWaveletResidual

    torch.manual_seed(4)
    layer = AdaptiveWaveletResidual(128, 32)
    x = torch.randn(2, 128, 9, 13)
    actual = layer(x)
    torch.testing.assert_close(actual, x, rtol=0, atol=0)
    actual.square().mean().backward()
    assert layer.output_proj.weight.grad.abs().sum() > 0

    layer.zero_grad()
    with torch.no_grad():
        layer.output_proj.weight.normal_(std=.01)
    layer(x).square().mean().backward()
    for parameter in (layer.input_proj.weight, layer.subband_conv.weight,
                      layer.band_gate[-1].weight, layer.spatial_conv.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0


def test_presnet_wavelet_preserves_baseline_initialization_and_feature_values():
    torch.set_num_threads(2)
    torch.manual_seed(8)
    baseline = PResNet(18, pretrained=False, freeze_norm=False).eval()
    rng_after_baseline = torch.get_rng_state()
    torch.manual_seed(8)
    modified = PResNet(18, pretrained=False, freeze_norm=False, wavelet_channels=32).eval()
    assert torch.equal(torch.get_rng_state(), rng_after_baseline)
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(modified.state_dict()[name], value, rtol=0, atol=0)
    image = torch.randn(2, 3, 64, 96)
    with torch.inference_mode():
        reference, actual = baseline(image), modified(image)
    for first, second in zip(reference, actual):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert [feature.shape[1] for feature in actual] == [64, 128, 256, 512]


def test_presnet_wavelet_affects_c3_and_following_stages_only():
    torch.set_num_threads(2)
    model = PResNet(18, pretrained=False, freeze_norm=False, wavelet_channels=32).eval()
    x = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        before = model(x)
        model.wavelet_residual.output_proj.weight.normal_(std=.02)
        after = model(x)
    torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
    for previous, current in zip(before[1:], after[1:]):
        assert (previous - current).abs().max() > 1e-6


def test_wavelet_requires_c3_stage():
    with pytest.raises(ValueError, match='C3'):
        PResNet(18, num_stages=1, return_idx=[0], pretrained=False, wavelet_channels=32)


@pytest.mark.parametrize(('freeze_at', 'trainable'), [(1, True), (2, False)])
def test_wavelet_freezing_follows_the_c3_stage(freeze_at, trainable):
    model = PResNet(18, pretrained=False, freeze_at=freeze_at, wavelet_channels=32)
    assert all(p.requires_grad == trainable for p in model.wavelet_residual.parameters())
    assert all(p.requires_grad == trainable for p in model.res_layers[1].parameters())
