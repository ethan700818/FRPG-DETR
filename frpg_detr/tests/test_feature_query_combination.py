from pathlib import Path

import torch

from src.core import YAMLConfig


CONFIGS = Path(__file__).resolve().parents[1] / 'configs' / 'frpg_detr'


def test_feature_query_combination_starts_at_v1_and_trains_all_three():
    torch.set_num_threads(2)
    overrides = {'eval_spatial_size': [64, 64],
                 'RTDETRTransformer': {'num_queries': 16, 'num_denoising': 8}}
    torch.manual_seed(0)
    baseline = YAMLConfig(str(CONFIGS/'rtdetr_r18_hituav_5class.yml'), **overrides).model.eval()
    torch.manual_seed(0)
    cfg = YAMLConfig(str(CONFIGS/'rtdetr_r18_hituav_5class_abc_feature_query.yml'), **overrides)
    model = cfg.model.eval()
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    images = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        old, new = baseline(images), model(images)
    for key in ('pred_logits', 'pred_boxes'):
        torch.testing.assert_close(old[key], new[key], atol=1e-6, rtol=1e-5)

    targets = [{'labels': torch.tensor([4]), 'boxes': torch.tensor([[.5, .5, .2, .3]])},
               {'labels': torch.empty(0, dtype=torch.long), 'boxes': torch.empty(0, 4)}]
    model.train()
    trainable = (model.backbone.wavelet_residual.output_proj.weight,
                 model.encoder.ccff_attender.residual_gain,
                 model.decoder.query_patterns.output_proj.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images, targets)
        assert outputs['pred_logits'].shape == (2, 16, 5)
        assert outputs['dn_aux_outputs']
        losses = cfg.criterion(outputs, targets)
        assert all(torch.isfinite(value) for value in losses.values())
        sum(losses.values()).backward()
        for parameter in trainable:
            assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
        optimizer.step()
    for parameter in (model.backbone.wavelet_residual.band_gate[-1].weight,
                      model.encoder.ccff_attender.weight_generator.weight,
                      model.decoder.query_patterns.patterns):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0

    restored = YAMLConfig(str(CONFIGS/'rtdetr_r18_hituav_5class_abc_feature_query.yml'), **overrides).model
    restored.load_state_dict(model.state_dict(), strict=True)
