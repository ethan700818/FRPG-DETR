import torch

from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer


def make_decoder(patterns=0):
    return RTDETRTransformer(num_classes=5, hidden_dim=32, feat_channels=[32]*3,
                            num_queries=12, num_layers=2, nhead=4, dim_feedforward=64,
                            num_denoising=8, query_pattern_count=patterns,
                            query_pattern_pool=32, query_pattern_hidden_dim=16)


def test_pattern_selection_initialization_and_encoder_loss_gradient():
    torch.set_num_threads(2)
    torch.manual_seed(5)
    baseline = make_decoder().eval()
    torch.manual_seed(5)
    modified = make_decoder(8).eval()
    features = [torch.randn(2, 32, n, n) for n in (8, 4, 2)]
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, modified.state_dict()[key], rtol=0, atol=0)
    a, b = baseline(features), modified(features)
    torch.testing.assert_close(a['pred_boxes'], b['pred_boxes'])
    torch.testing.assert_close(a['pred_logits'], b['pred_logits'])

    targets = [{'labels': torch.tensor([0]), 'boxes': torch.tensor([[.5,.5,.2,.3]])}]*2
    output = modified.train()(features, targets)
    assert output['pred_boxes'].shape == (2, 12, 4)
    assert output['dn_aux_outputs']
    enc = output['aux_outputs'][-1]
    (enc['pred_logits'].square().mean() + enc['pred_boxes'].square().mean()).backward()
    grad = modified.query_patterns.output_proj.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_pattern_selection_masks_invalid_anchors_and_preserves_unique_gathers():
    torch.manual_seed(9)
    decoder = make_decoder(8).eval()
    # Edge positions of a 100x100 map contain invalid anchors.
    shapes = [[100, 100], [50, 50], [25, 25]]
    memory = torch.randn(1, 13125, 32)
    query, refs, boxes, logits = decoder._get_decoder_input(memory, shapes)
    assert torch.isfinite(refs).all()
    assert torch.isfinite(query).all() and logits.shape == (1,12,5)
    assert boxes[0].unique(dim=0).shape[0] == 12
    torch.testing.assert_close(refs.sigmoid(), boxes)


def test_pattern_content_depends_on_geometry_and_learned_bank():
    from src.zoo.rtdetr.pattern_query_selection import PatternProposalRefinement

    torch.manual_seed(3)
    layer = PatternProposalRefinement(32, 8, 16, 3)
    with torch.no_grad():
        layer.output_proj.weight.normal_(0, .1)
    features = torch.randn(2, 12, 32, requires_grad=True)
    boxes = torch.rand(2, 12, 4)
    levels = torch.zeros(2, 12, dtype=torch.long)
    enhanced = layer(features, boxes, levels)
    shifted = layer(features, (boxes + .1).clamp_max(.99), levels)
    assert (enhanced-shifted).abs().max() > 1e-5
    enhanced.square().mean().backward()
    assert layer.patterns.grad.abs().sum() > 0
    assert layer.weight_generator[-1].weight.grad.abs().sum() > 0
