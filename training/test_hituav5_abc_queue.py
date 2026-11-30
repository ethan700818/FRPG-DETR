import json
import sys

import pytest

import run_hituav5_abc as runner


@pytest.mark.parametrize(('queue', 'directory', 'variants'), [
    ('ab-bc-queue', 'hituav5_v1_abc_ab_bc_queue', ('ab_feature_query', 'bc_feature_query')),
    ('single-module-queue', 'hituav5_v1_abc_single_module_queue',
     ('a_feature_query', 'b_feature_query', 'c_feature_query')),
])
def test_formal_queue_runs_serially_and_preserves_completed_runs(
        monkeypatch, tmp_path, queue, directory, variants):
    hashes = {'val': 'official-annotations'}
    monkeypatch.setattr(runner, 'OUTPUT', tmp_path)
    monkeypatch.setattr(runner, 'validate_data', lambda: hashes)
    command = ['run_hituav5_abc.py', queue, '--batch', '12', '--val-batch', '16']
    monkeypatch.setattr(sys, 'argv', command)
    status_file = tmp_path / directory / 'status.json'
    calls = []

    def complete_variant(mode, variant, args, resume, actual_hashes):
        status = json.loads(status_file.read_text(encoding='utf-8'))
        assert status['active'] == variant
        assert status['variants'][variant] == 'running'
        if calls:
            assert status['variants'][calls[-1]] == 'completed'
        assert mode == 'formal' and not resume and actual_hashes == hashes
        assert (args.batch, args.val_batch) == (12, 16)
        calls.append(variant)
        output = runner.variant_output(variant) / 'formal'
        output.mkdir(parents=True)
        runner.write_json(output / 'summary.json', {'epochs_completed': 120})

    monkeypatch.setattr(runner, 'run_variant', complete_variant)
    runner.main()
    assert calls == list(variants)
    assert json.loads(status_file.read_text(encoding='utf-8'))['variants'] == dict.fromkeys(
        variants, 'completed'
    )

    monkeypatch.setattr(sys, 'argv', [*command, '--resume'])
    runner.main()
    assert calls == list(variants)
    assert not (status_file.parent / 'active.lock').exists()


@pytest.mark.parametrize(('variant', 'switches'), [
    ('a_feature_query', (32, 0, 0)),
    ('b_feature_query', (0, 32, 0)),
    ('c_feature_query', (0, 0, 50)),
])
def test_single_module_config_only_changes_requested_switches(monkeypatch, variant, switches):
    monkeypatch.syspath_prepend(str(runner.CODE))
    from src.core.yaml_utils import load_config

    configs = runner.ROOT / 'training/configs'
    common = load_config(str(configs / 'rtdetr_r18_hituav_5class_abc_feature_query.yml'))
    actual = load_config(str(configs / f'rtdetr_r18_hituav_5class_abc_{variant}.yml'))
    keys = [('PResNet', 'wavelet_channels'), ('HybridEncoder', 'ccff_attender_channels'),
            ('RTDETRTransformer', 'query_pattern_count')]
    assert tuple(actual[section].pop(key) for section, key in keys) == switches
    for section, key in keys:
        common[section].pop(key)
    assert actual.pop('output_dir') == f'../../training/output/hituav5_v1_abc_{variant}/formal/model'
    assert actual.pop('summary_dir').endswith(f'hituav5_v1_abc_{variant}/formal/model/tensorboard')
    for key in ('output_dir', 'summary_dir', '__include__'):
        common.pop(key)
    actual.pop('__include__')
    assert actual == common
