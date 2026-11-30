"""Run the official trainer, retain logs/status, then evaluate val-selected best on test."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--checkpoint-freq', type=int, help='interval in epochs for additional checkpoints')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error('--batch-size must be positive')
    if args.checkpoint_freq is not None and args.checkpoint_freq <= 0:
        parser.error('--checkpoint-freq must be positive')
    if args.smoke and args.batch_size > 16:
        parser.error('the 16-image smoke split requires --batch-size <= 16')
    root = Path(__file__).resolve().parents[1]
    code = root / 'experiments' / 'rtdetrv2_feedback'
    mode = 'smoke' if args.smoke else 'baseline'
    run_dir = root / 'training' / 'output' / f'{mode}_r18_5class'
    output = run_dir / 'model'
    config = root / 'training' / 'configs' / 'rtdetr_r18_hituav_5class.yml'
    annotations = '../../datasets/normal_json/coco_5class'
    dataset_report = root / 'datasets' / 'normal_json' / 'coco_5class' / 'dataset_report.json'
    weights = root / 'weights' / 'rtdetr_r18vd_dec3_6x_coco_from_paddle.pth'
    if not dataset_report.is_file():
        raise FileNotFoundError(f'{dataset_report}. Run training/prepare_hituav.py first.')
    if (output / 'last.pth').exists() and not args.resume:
        raise RuntimeError(f'Checkpoint already exists: {output}; use --resume to continue.')
    if args.resume and not (output / 'last.pth').exists():
        raise FileNotFoundError(output / 'last.pth')
    if not args.resume and not weights.is_file():
        raise FileNotFoundError(f'{weights}. See training/README.md for the official download.')
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1',
           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0'}
    trainer = [sys.executable, '-u', 'tools/train.py', '-c', str(config),
               '--device', 'cuda', '--seed', '0', '--use-amp']
    cmd = trainer + ['--output-dir', str(output), '--summary-dir', str(output / 'tensorboard')]
    if args.resume:
        cmd += ['--resume', str(output / 'last.pth')]
    else:
        cmd += ['--tuning', str(weights)]
    batch_overrides = []
    if args.batch_size != 4:
        # Preserve the warmup and EMA horizons in images when changing batch size.
        warmup = math.ceil(2000 * 4 / args.batch_size)
        batch_overrides = [f'train_dataloader.total_batch_size={args.batch_size}',
                           f'val_dataloader.total_batch_size={args.batch_size}',
                           f'lr_warmup_scheduler.warmup_duration={warmup}',
                           f'ema.warmups={warmup}', f'ema.decay={0.9999 ** (args.batch_size / 4)}']
    train_overrides = batch_overrides.copy()
    if args.checkpoint_freq is not None:
        train_overrides.append(f'checkpoint_freq={args.checkpoint_freq}')
    if args.smoke:
        train_overrides += ['epoches=1', 'print_freq=1',
                            f'train_dataloader.dataset.ann_file={annotations}/train_smoke.json',
                            f'val_dataloader.dataset.ann_file={annotations}/val_smoke.json']
    if train_overrides:
        cmd += ['-u', *train_overrides]
    state = {'status': 'starting', 'pid': os.getpid(), 'command': cmd,
             'started_at': datetime.datetime.now().astimezone().isoformat(), 'output_dir': str(output)}

    def save(status, **extra):
        state.update(status=status, updated_at=datetime.datetime.now().astimezone().isoformat(), **extra)
        (run_dir / 'status.json').write_text(json.dumps(state, indent=2), encoding='utf-8')

    # Save exact runtime packages and upstream source state for later comparisons.
    shutil.copyfile(config, run_dir / 'experiment_config.yml')
    shutil.copyfile(dataset_report, run_dir / 'dataset_report.json')
    for filename, command in [('packages.txt', [sys.executable, '-m', 'pip', 'freeze']),
                              ('upstream_commit.txt', ['git', 'rev-parse', 'HEAD']),
                              ('source_changes.patch', ['git', 'diff'])]:
        result = subprocess.run(command, cwd=code, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
        (run_dir / filename).write_text(result.stdout, encoding='utf-8')
    save('training')
    with (run_dir / 'train.log').open('a' if args.resume else 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT)
        save('training', trainer_pid=proc.pid)
        result = proc.wait()
    if result:
        save('failed', stage='training', exit_code=result)
        sys.exit(result)
    if args.smoke:
        save('completed', exit_code=0)
        return
    # No test feedback enters training or checkpoint selection.
    evaluation = trainer + ['--test-only', '--resume', str(output / 'best.pth'),
                  '--output-dir', str(output / 'test'), '--summary-dir', str(output / 'test' / 'tensorboard'),
                  '-u', *batch_overrides, 'val_dataloader.dataset.img_folder=../../datasets/normal_json/test',
                  f'val_dataloader.dataset.ann_file={annotations}/test.json']
    save('evaluating_test', evaluation_command=evaluation)
    with (run_dir / 'test.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(evaluation, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if result == 0:
        epochs = [json.loads(line) for line in (output / 'log.txt').read_text().splitlines() if line.strip()]
        best = max(epochs, key=lambda item: item['test_coco_eval_bbox'][0])
        test_log = (run_dir / 'test.log').read_text(encoding='utf-8')
        metrics = {description.strip(): float(value) for description, value in
                   re.findall(r'^ (Average (?:Precision|Recall).*?) = ([0-9.-]+)', test_log, re.MULTILINE)}
        summary = {'best_epoch_zero_based': best['epoch'], 'best_val_coco_bbox': best['test_coco_eval_bbox'],
                   'test_metrics': metrics, 'best_checkpoint': str(output / 'best.pth')}
        (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    save('completed' if result == 0 else 'failed', stage='test', exit_code=result)
    if result:
        sys.exit(result)


if __name__ == '__main__':
    main()
