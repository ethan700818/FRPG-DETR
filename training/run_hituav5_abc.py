"""Profile and train v1 ABC and its ablations on the official five-class split."""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'experiments/rtdetrv2_feedback'
DATA = ROOT / 'datasets/normal_json/coco_5class'
INITIAL = ROOT / 'weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth'
OUTPUT = ROOT / 'training/output'
VARIANT_SUFFIX = {
    'e0_feature_query': '_e0_feature_query',
    'feature_query': '_feature_query', 'ac_feature_query': '_ac_feature_query',
    'ab_feature_query': '_ab_feature_query', 'bc_feature_query': '_bc_feature_query',
    'a_feature_query': '_a_feature_query', 'b_feature_query': '_b_feature_query',
    'c_feature_query': '_c_feature_query',
}
FORMAL_QUEUES = {
    'ab-bc-queue': ('hituav5_v1_abc_ab_bc_queue', ('ab_feature_query', 'bc_feature_query')),
    'single-module-queue': ('hituav5_v1_abc_single_module_queue',
                            ('a_feature_query', 'b_feature_query', 'c_feature_query')),
}
EPOCHS = 120
CLASSES = ('Person', 'Car', 'Bicycle', 'OtherVehicle', 'DontCare')


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_data():
    report = json.loads((DATA / 'dataset_report.json').read_text(encoding='utf-8'))
    categories = [(c['id'], c['name']) for c in report['categories']]
    if categories != list(enumerate(CLASSES)):
        raise ValueError(f'Unexpected categories: {categories}')
    hashes = {}
    for split, expected in (('train', 2029), ('val', 290), ('test', 579)):
        record = report['splits'][split]
        digest = file_hash(DATA / f'{split}.json')
        if record['images'] != expected or record['converted_sha256'] != digest:
            raise ValueError(f'Unexpected HIT-UAV {split} annotations')
        hashes[split] = digest
    return hashes


def monitor_gpu(process, destination):
    with destination.open('w', encoding='utf-8', buffering=1) as log:
        log.write('elapsed_s,memory_used_mib,memory_free_mib,gpu_util_percent\n')
        start = time.monotonic()
        while process.poll() is None:
            try:
                row = subprocess.check_output(
                    ['nvidia-smi', '-i', '0', '--query-gpu=memory.used,memory.free,utilization.gpu',
                     '--format=csv,noheader,nounits'],
                    text=True, stderr=subprocess.DEVNULL, timeout=4,
                ).strip()
                log.write(f'{time.monotonic() - start:.2f},{row}\n')
            except (OSError, subprocess.SubprocessError):
                return
            time.sleep(.5)


def launch(arguments, log_path, gpu_path):
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1',
           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': '0'}
    with log_path.open('a', encoding='utf-8') as log:
        process = subprocess.Popen(arguments, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
        monitor = threading.Thread(target=monitor_gpu, args=(process, gpu_path), daemon=True)
        monitor.start()
        try:
            return process.wait()
        finally:
            monitor.join()


def summarize_test(evaluation):
    precision = evaluation['precision'][:, :, :, 0, -1]
    if tuple(evaluation['params'].catIds) != tuple(range(len(CLASSES))) or precision.shape != (10, 101, 5):
        raise ValueError('Expected five-class COCO precision with 10 IoU and 101 recall thresholds')

    def ap(values):
        valid = values[values >= 0]
        return float(valid.mean()) if len(valid) else None

    return {'test_ap50_95': ap(precision), 'test_ap50': ap(precision[0]),
            'test_ap75': ap(precision[5]), 'test_ap50_95_by_class': {
                name: ap(precision[:, :, i]) for i, name in enumerate(CLASSES)
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('capacity', 'formal', *FORMAL_QUEUES))
    parser.add_argument('--variant', choices=VARIANT_SUFFIX)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--val-batch', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.batch, args.val_batch) < 1:
        parser.error('batch sizes must be positive')
    if args.resume and args.stage == 'capacity':
        parser.error('capacity runs cannot resume')
    queue = FORMAL_QUEUES.get(args.stage)
    if queue and args.variant:
        parser.error('a queue selects its own variants')
    hashes = validate_data()
    if queue:
        run_formal_queue(args, hashes, *queue)
    else:
        run_variant(args.stage, args.variant or 'feature_query', args, args.resume, hashes)


def variant_output(variant):
    return OUTPUT / ('hituav5_v1_abc' + VARIANT_SUFFIX[variant])


def run_formal_queue(args, hashes, directory, variants):
    queue = OUTPUT / directory
    queue.mkdir(parents=True, exist_ok=True)
    lock = queue / 'active.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    entries = dict.fromkeys(variants, 'queued')
    status_file = queue / 'status.json'

    def save(status, active=None, **extra):
        now = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
        write_json(status_file, {'status': status, 'pid': os.getpid(), 'active': active,
                                 'variants': entries, 'batch': args.batch,
                                 'validation_batch': args.val_batch, 'updated_at': now, **extra})

    try:
        if status_file.exists() and not args.resume:
            raise ValueError('The queue already exists. Use --resume to continue it.')
        for variant in entries:
            recipe_file = variant_output(variant) / 'formal/recipe.json'
            if recipe_file.is_file():
                recipe = json.loads(recipe_file.read_text(encoding='utf-8'))
                if (recipe['batch'], recipe['validation_batch']) != (args.batch, args.val_batch):
                    raise ValueError(f'{variant} already has a different batch recipe')
        for variant in entries:
            stage = variant_output(variant) / 'formal'
            summary = stage / 'summary.json'
            if summary.is_file():
                entries[variant] = 'completed'
                continue
            entries[variant] = 'running'
            save('running', variant)
            resume = args.resume and (stage / 'model/last.pth').is_file()
            try:
                run_variant('formal', variant, args, resume, hashes)
            except BaseException as exc:
                entries[variant] = 'failed'
                save('failed', variant, error=str(exc))
                raise
            entries[variant] = 'completed'
        save('completed')
    finally:
        lock.unlink()


def run_variant(stage, variant, args, resume, hashes):
    config = ROOT / f'training/configs/rtdetr_r18_hituav_5class_abc{VARIANT_SUFFIX[variant]}.yml'
    mode_dir = 'formal' if stage == 'formal' else f'capacity_bs{args.batch}_v{args.val_batch}'
    run = variant_output(variant) / mode_dir
    model = run / 'model'
    last = model / 'last.pth'
    run.mkdir(parents=True, exist_ok=True)
    lock = run / 'active.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        if last.exists() != resume:
            raise ValueError(f'checkpoint presence must match --resume: {last}')
        run_training(stage, variant, config, args, run, model, last, resume, hashes)
    finally:
        lock.unlink()


def run_training(stage, variant, config, args, run, model, last, resume, hashes):
    status_file = run / 'status.json'
    epochs = EPOCHS if stage == 'formal' else 1
    warmup = math.ceil(8000 / args.batch)
    overrides = [f'epoches={epochs}', f'train_dataloader.total_batch_size={args.batch}',
                 f'val_dataloader.total_batch_size={args.val_batch}',
                 f'lr_warmup_scheduler.warmup_duration={warmup}', f'ema.warmups={warmup}',
                 f'ema.decay={0.9999 ** (args.batch / 4)}']
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    recipe = {'stage': stage, 'batch': args.batch, 'validation_batch': args.val_batch,
              'epochs': epochs, 'seed': 0, 'annotation_sha256': hashes,
              'initializer_sha256': file_hash(INITIAL), 'config_sha256': file_hash(config),
              'source_revision': revision, 'overrides': overrides, 'variant': variant}
    recipe_file = run / 'recipe.json'
    if resume:
        previous = json.loads(recipe_file.read_text(encoding='utf-8'))
        if previous != recipe:
            raise ValueError('Resume requires the original source revision, data and training recipe')
    else:
        write_json(recipe_file, recipe)
    common = [sys.executable, '-B', '-u', 'tools/train.py', '-c', str(config),
              '--device', 'cuda', '--seed', '0', '--use-amp']
    train = [*common, '--output-dir', str(model), '--summary-dir', str(model / 'tensorboard')]
    train += ['--resume', str(last)] if resume else ['--tuning', str(INITIAL)]
    train += ['-u', *overrides]

    def set_status(phase, **extra):
        now = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
        write_json(status_file, {**recipe, 'status': phase, 'updated_at': now, 'pid': os.getpid(), **extra})

    try:
        set_status('training')
        if launch(train, run / 'train.log', run / 'gpu_train.csv'):
            raise RuntimeError('Trainer failed. See train.log')
        records = [json.loads(line) for line in (model / 'log.txt').read_text(encoding='utf-8').splitlines()]
        if [entry['epoch'] for entry in records] != list(range(epochs)):
            raise RuntimeError('The epoch log is incomplete')
        best = max(records, key=lambda row: row['test_coco_eval_bbox'][0])
        result = {'epochs_completed': len(records), 'best_epoch': best['epoch'] + 1,
                  'best_val_coco_bbox': best['test_coco_eval_bbox'],
                  'amp_updates': sum(row['train_amp_effective_updates'] for row in records),
                  'amp_overflows': sum(row['train_amp_overflows'] for row in records)}
        if stage == 'formal':
            set_status('evaluating_test', **result)
            test = run / 'test'
            evaluate = [*common, '--test-only', '--resume', str(model / 'best.pth'),
                        '--output-dir', str(test), '--summary-dir', str(test / 'tensorboard'),
                        '-u', *overrides,
                        'val_dataloader.dataset.img_folder=../../datasets/normal_json/test',
                        'val_dataloader.dataset.ann_file=../../datasets/normal_json/coco_5class/test.json']
            if launch(evaluate, run / 'test.log', run / 'gpu_test.csv'):
                raise RuntimeError('Test evaluation failed. See test.log')
            import torch

            evaluation = torch.load(test / 'eval.pth', map_location='cpu', weights_only=False)
            result.update(summarize_test(evaluation))
        write_json(run / 'summary.json', result)
        set_status('completed', **result)
    except BaseException as exc:
        set_status('failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
