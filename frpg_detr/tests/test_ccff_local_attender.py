import pytest
import torch
from torch.nn import functional as F

from src.zoo.rtdetr.hybrid_encoder import HybridEncoder


def stacked_pool(values, attention, offsets):
    height, width = values.shape[-2:]
    padded = F.pad(values, (2, 2, 2, 2), mode='replicate')
    neighbors = [
        F.interpolate(padded[:, :, 2 + dy:2 + dy + height, 2 + dx:2 + dx + width],
                      scale_factor=2, mode='nearest')
        for dy, dx in offsets
    ]
    return (torch.stack(neighbors, dim=2) * attention.unsqueeze(1)).sum(2)


def test_17_neighbor_pool_matches_stacked_values_and_gradients():
    from src.zoo.rtdetr.ccff_local_attender import JointLocalAttender

    torch.manual_seed(5)
    module = JointLocalAttender(8, 4).double().train()
    value = torch.randn(2, 8, 3, 5, dtype=torch.double, requires_grad=True)
    logits = torch.randn(2, 17, 6, 10, dtype=torch.double, requires_grad=True)
    attention = logits.softmax(1)
    actual = module.pool(value, attention)
    expected = stacked_pool(value, attention, module.offsets)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    direction = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, (value, logits), direction, retain_graph=True)
    reference = torch.autograd.grad(expected, (value, logits), direction)
    for measured, wanted in zip(gradients, reference):
        torch.testing.assert_close(measured, wanted, rtol=1e-12, atol=1e-12)


def test_joint_attender_starts_at_nearest_and_learns_both_guides():
    from src.zoo.rtdetr.ccff_local_attender import JointLocalAttender

    torch.manual_seed(6)
    module = JointLocalAttender(8, 4).train()
    fine = torch.randn(2, 8, 6, 10, requires_grad=True)
    coarse = torch.randn(2, 8, 3, 5, requires_grad=True)
    wanted = F.interpolate(coarse, scale_factor=2, mode='nearest')
    torch.testing.assert_close(module(fine, coarse), wanted, rtol=0, atol=0)
    module(fine, coarse).square().mean().backward()
    assert module.residual_gain.grad.abs().sum() > 0
    module.zero_grad()
    with torch.no_grad():
        module.residual_gain.fill_(.1)
    output = module(fine, coarse)
    output.square().mean().backward()
    for weight in (module.fine_proj.weight, module.coarse_proj.weight, module.weight_generator.weight):
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
    assert torch.isfinite(fine.grad).all() and torch.isfinite(coarse.grad).all()


def test_hybrid_encoder_inserts_only_second_top_down_and_preserves_initialization():
    settings = dict(in_channels=[8, 16, 32], hidden_dim=16, nhead=4,
                    dim_feedforward=32, num_encoder_layers=1, expansion=.5)
    torch.manual_seed(11)
    native = HybridEncoder(**settings).eval()
    torch.manual_seed(11)
    modified = HybridEncoder(**settings, ccff_attender_channels=4).eval()
    for name, value in native.state_dict().items():
        torch.testing.assert_close(modified.state_dict()[name], value, rtol=0, atol=0)
    feats = [torch.randn(2, 8, 16, 24), torch.randn(2, 16, 8, 12), torch.randn(2, 32, 4, 6)]
    with torch.no_grad():
        wanted, actual = native(feats), modified(feats)
    for a, b in zip(wanted, actual):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_invalid_attender_scale_is_reported():
    from src.zoo.rtdetr.ccff_local_attender import JointLocalAttender

    module = JointLocalAttender(8, 4)
    with pytest.raises(ValueError, match='twice'):
        module(torch.randn(2, 8, 7, 10), torch.randn(2, 8, 3, 5))
    with pytest.raises(ValueError, match='17'):
        JointLocalAttender(8, 4, neighbors=5)
