"""CPU checks for DroneVehicle experiment isolation and shutdown sequencing."""

import argparse
import sys
from types import SimpleNamespace

import pytest
import yaml

import run_dronevehicle_ir_hbb as runner


def test_ablation_overrides_only_change_requested_modules(tmp_path):
    switches = ('PResNet.wavelet_channels', 'HybridEncoder.ccff_attender_channels',
                'RTDETRTransformer.query_pattern_count')
    settings = {}
    for variant in runner.VARIANTS:
        settings[variant] = {
            k: yaml.safe_load(v)
            for k, v in (item.split('=', 1)
                         for item in runner.training_overrides(variant, tmp_path, 48, 64))
        }
    assert [tuple(row[k] for k in switches) for row in settings.values()] == [
        (0, 0, 0), (32, 32, 50), (32, 32, 0), (0, 32, 50), (32, 0, 50),
    ]
    common = [{k: v for k, v in row.items() if k not in switches} for row in settings.values()]
    assert all(row == common[0] for row in common)
    assert common[0]['val_dataloader.dataset.ann_file'] == str(tmp_path / 'annotations/val.json')
    assert common[0]['lr_warmup_scheduler.warmup_duration'] == 167


@pytest.mark.parametrize('failure', [None, 'bc'])
def test_queue_only_shuts_down_after_every_experiment(monkeypatch, tmp_path, failure):
    queue = tmp_path / 'queue'
    ran = []
    shutdown = []
    args = argparse.Namespace(data=tmp_path, output=queue, weights=tmp_path / 'weights.pth',
                              batch=48, val_batch=64, source_revision='revision',
                              resume=False, shutdown_on_success=True)
    monkeypatch.setitem(sys.modules, 'fcntl',
                        SimpleNamespace(flock=lambda *args: None, LOCK_EX=1, LOCK_NB=2))
    monkeypatch.setattr(runner, 'inspect_dataset', lambda path: ({'val': 'sha'}, {1}))
    monkeypatch.setattr(runner, 'sha256', lambda path: 'sha')
    monkeypatch.setattr(runner.os, 'sync', lambda: None, raising=False)
    monkeypatch.setattr(runner, 'check_shutdown_safe', lambda: None)

    def train(run, recipe, weights, data, ids):
        ran.append(recipe['variant'])
        assert runner.read_json(queue / 'status.json')['active'] == recipe['variant']
        if recipe['variant'] == failure:
            raise RuntimeError('fault')
        return {'epochs_completed': 120}

    def poweroff(command, *, check):
        assert check and command == ['/usr/bin/shutdown']
        assert set(runner.read_json(queue / 'summary.json')) == set(runner.VARIANTS)
        assert runner.read_json(queue / 'status.json')['status'] == 'shutdown_requested'
        shutdown.append(command)

    monkeypatch.setattr(runner, 'train_variant', train)
    monkeypatch.setattr(runner.subprocess, 'run', poweroff)
    if failure:
        with pytest.raises(RuntimeError, match='fault'):
            runner.run_queue(args)
        assert ran == ['baseline', 'abc', 'ab', 'bc']
        assert runner.read_json(queue / 'status.json')['status'] == 'failed'
        assert not shutdown
    else:
        runner.run_queue(args)
        assert ran == list(runner.VARIANTS)
        assert len(shutdown) == 1
