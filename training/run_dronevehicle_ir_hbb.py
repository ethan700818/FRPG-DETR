"""Run the five single-position RT-DETR v1 ablations on DroneVehicle IR HBB."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from run_hituav5_abc import ROOT, launch, write_json


CONFIG = ROOT / 'training/configs/rtdetr_r18_dronevehicle_ir_hbb.yml'
CLASSES = ('car', 'truck', 'bus', 'van', 'freight_car')
SPLIT_SIZES = {'train': 17990, 'val': 1469, 'test': 8980}
VARIANTS = ('baseline', 'abc', 'ab', 'bc', 'ac')
EPOCHS = 120
SEED = 0


def split_overrides(key, data, split):
    return [
        f'{key}.dataset.img_folder={json.dumps(str(data / "images" / split))}',
        f'{key}.dataset.ann_file={json.dumps(str(data / "annotations" / (split + ".json")))}',
    ]


def training_overrides(variant, data, batch, val_batch):
    variant = variant.lower()
    if variant not in VARIANTS or min(batch, val_batch) < 1:
        raise ValueError('Expected a known variant and positive batch sizes')
    modules = '' if variant == 'baseline' else variant
    data = Path(data).resolve()
    warmup = math.ceil(8000 / batch)
    return [
        f'epoches={EPOCHS}',
        f'train_dataloader.total_batch_size={batch}',
        f'val_dataloader.total_batch_size={val_batch}',
        f'lr_warmup_scheduler.warmup_duration={warmup}',
        f'ema.warmups={warmup}',
        f'ema.decay={0.9999 ** (batch / 4)}',
        f'PResNet.wavelet_channels={32 if "a" in modules else 0}',
        f'HybridEncoder.ccff_attender_channels={32 if "b" in modules else 0}',
        'HybridEncoder.ccff_attender_neighbors=17',
        f'RTDETRTransformer.query_pattern_count={50 if "c" in modules else 0}',
        'RTDETRTransformer.query_pattern_pool=1000',
        'RTDETRTransformer.query_pattern_hidden_dim=64',
        *split_overrides('train_dataloader', data, 'train'),
        *split_overrides('val_dataloader', data, 'val'),
    ]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def source_revision(explicit):
    stamp = ROOT / 'REVISION'
    return explicit or (stamp.read_text(encoding='utf-8').strip() if stamp.is_file() else None)


def inspect_dataset(data):
    hashes = {}
    ids = {}
    for split, count in SPLIT_SIZES.items():
        path = data / 'annotations' / f'{split}.json'
        metadata = read_json(path)
        categories = {category['id']: category['name'] for category in metadata['categories']}
        if categories != dict(enumerate(CLASSES)):
            raise ValueError(f'{split} categories differ from the five DroneVehicle classes')
        images = metadata['images']
        ids[split] = {image['id'] for image in images}
        if len(images) != count or len(ids[split]) != count:
            raise ValueError(f'Expected {count} unique images in {split}')
        image_root = data / 'images' / split
        for image in images:
            name = Path(image['file_name'])
            if name.is_absolute() or '..' in name.parts or not (image_root / name).is_file():
                raise ValueError(f'Missing or invalid {split} image: {name}')
        for annotation in metadata['annotations']:
            if (annotation['image_id'] not in ids[split] or annotation['category_id'] not in categories
                    or len(annotation['bbox']) != 4):
                raise ValueError(f'Invalid COCO HBB annotation in {split}: {annotation["id"]}')
        hashes[split] = sha256(path)
    return hashes, ids['test']


def verify_checkpoints(model):
    records = [json.loads(line) for line in (model / 'log.txt').read_text(encoding='utf-8').splitlines()]
    if [record['epoch'] for record in records] != list(range(EPOCHS)):
        raise ValueError(f'Incomplete epoch log: {model / "log.txt"}')
    if any(len(record['test_coco_eval_bbox']) != 12 or
           not all(math.isfinite(value) for value in record['test_coco_eval_bbox'])
           for record in records):
        raise ValueError(f'Invalid validation metrics: {model / "log.txt"}')
    best = max(records, key=lambda row: row['test_coco_eval_bbox'][0])
    import torch

    for name, epoch in (('best.pth', best['epoch']), ('last.pth', EPOCHS - 1)):
        state = torch.load(model / name, map_location='cpu', weights_only=False)
        if state.get('last_epoch') != epoch or not state.get('ema', {}).get('module'):
            raise ValueError(f'Unexpected epoch or missing EMA state: {model / name}')
        del state
    return {
        'epochs_completed': len(records), 'best_epoch': best['epoch'] + 1,
        'best_val_coco_bbox': best['test_coco_eval_bbox'],
        'amp_updates': sum(row['train_amp_effective_updates'] for row in records),
        'amp_overflows': sum(row['train_amp_overflows'] for row in records),
    }


def summarize_test(path, expected_ids):
    import torch

    evaluation = torch.load(path, map_location='cpu', weights_only=False)
    params = evaluation['params']
    precision = evaluation['precision']
    if (tuple(params.catIds) != tuple(range(len(CLASSES))) or
            len(params.imgIds) != len(expected_ids) or set(params.imgIds) != expected_ids or
            precision.shape != (10, 101, len(CLASSES), 4, 3)):
        raise ValueError(f'Evaluation does not match the DroneVehicle test set: {path}')

    def ap(values):
        valid = values[values >= 0]
        if len(valid) == 0 or not math.isfinite(float(valid.mean())):
            raise ValueError(f'Evaluation lacks finite precision values: {path}')
        return float(valid.mean())

    all_area = precision[:, :, :, 0, -1]
    return {
        'test_ap50_95': ap(all_area), 'test_ap50': ap(all_area[0]), 'test_ap75': ap(all_area[5]),
        'test_ap50_95_by_class': {
            name: ap(all_area[:, :, index]) for index, name in enumerate(CLASSES)
        },
    }


def train_variant(run, recipe, weights, data, test_ids):
    model = run / 'model'
    test = run / 'test'
    common = [sys.executable, '-B', '-u', 'tools/train.py', '-c', str(CONFIG),
              '--device', 'cuda', '--seed', str(SEED), '--use-amp']
    checkpoint = model / 'last.pth'
    resume = checkpoint.exists() or (model / 'best.pth').exists()
    train = [*common, '--output-dir', str(model), '--summary-dir', str(model / 'tensorboard'),
             *(['--resume', str(checkpoint)] if resume else ['--tuning', str(weights)]),
             '-u', *recipe['overrides']]
    if launch(train, run / 'train.log', run / 'gpu_train.csv'):
        raise RuntimeError(f'{run.name} training failed. See {run / "train.log"}')
    result = verify_checkpoints(model)
    test_overrides = [entry for entry in recipe['overrides']
                      if not entry.startswith('val_dataloader.dataset.')]
    test_overrides.extend(split_overrides('val_dataloader', data, 'test'))
    evaluate = [*common, '--test-only', '--resume', str(model / 'best.pth'),
                '--output-dir', str(test), '--summary-dir', str(test / 'tensorboard'),
                '-u', *test_overrides]
    if launch(evaluate, run / 'test.log', run / 'gpu_test.csv'):
        raise RuntimeError(f'{run.name} test failed. See {run / "test.log"}')
    result.update(summarize_test(test / 'eval.pth', test_ids))
    write_json(run / 'summary.json', result)
    return result


def check_shutdown_safe():
    gpu_tasks = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
        text=True, timeout=10).strip()
    if gpu_tasks:
        raise RuntimeError(f'GPU jobs still active: {gpu_tasks}')
    trash = Path('/root/.local/share/Trash')
    if trash.is_symlink() or (trash.exists() and (
            not trash.is_dir() or any(
                entry.name not in {'files', 'info'} or entry.is_symlink() or
                not entry.is_dir() or any(entry.iterdir())
                for entry in trash.iterdir()))):
        raise RuntimeError(f'AutoDL shutdown could clear data in {trash}; left it intact')


def run_queue(args):
    import fcntl

    data, output, weights = (path.resolve() for path in (args.data, args.output, args.weights))
    hashes, test_ids = inspect_dataset(data)
    common = {'data': str(data), 'weights': str(weights), 'epochs': EPOCHS, 'seed': SEED,
              'batch': args.batch, 'validation_batch': args.val_batch,
              'annotation_sha256': hashes, 'initializer_sha256': sha256(weights),
              'config_sha256': sha256(CONFIG),
              'source_revision': source_revision(args.source_revision)}
    recipes = {variant: {**common, 'variant': variant,
                         'overrides': training_overrides(variant, data, args.batch, args.val_batch)}
               for variant in VARIANTS}
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'active.lock').open('a+', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / 'recipe.json'
        if manifest.exists():
            if not args.resume or read_json(manifest) != recipes:
                raise ValueError('Use --resume with the original ablation recipes')
        else:
            if any((output / variant).exists() for variant in VARIANTS):
                raise ValueError('Existing run directories require a matching queue recipe')
            write_json(manifest, recipes)
        entries = dict.fromkeys(VARIANTS, 'queued')

        def status(phase, active=None, **extra):
            write_json(output / 'status.json',
                       {'status': phase, 'pid': os.getpid(), 'active': active, 'variants': entries,
                        'batch': args.batch, 'validation_batch': args.val_batch,
                        'updated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), **extra})

        results = {}
        active = None
        try:
            for active, recipe in recipes.items():
                run = output / active
                run.mkdir(exist_ok=True)
                if (run / 'recipe.json').exists() and read_json(run / 'recipe.json') != recipe:
                    raise ValueError(f'{active} recipe differs from the queue recipe')
                write_json(run / 'recipe.json', recipe)
                if (run / 'summary.json').exists():
                    result = verify_checkpoints(run / 'model')
                    result.update(summarize_test(run / 'test/eval.pth', test_ids))
                    if result != read_json(run / 'summary.json'):
                        raise ValueError(f'{active} summary differs from saved metrics')
                else:
                    entries[active] = 'running'
                    status('running', active)
                    result = train_variant(run, recipe, weights, data, test_ids)
                entries[active] = 'completed'
                results[active] = result
            active = None
            write_json(output / 'summary.json', results)
            status('completed')
        except BaseException as exc:
            if active is not None:
                entries[active] = 'failed'
            status('failed', active, error=str(exc))
            raise
        os.sync()
        if args.shutdown_on_success:
            try:
                check_shutdown_safe()
                status('shutdown_requested')
                os.sync()
                subprocess.run(['/usr/bin/shutdown'], check=True)
            except BaseException as exc:
                status('shutdown_failed', error=str(exc))
                os.sync()
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--val-batch', type=int, required=True)
    parser.add_argument('--source-revision', help='source commit (by default read from REVISION)')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--shutdown-on-success', action='store_true')
    args = parser.parse_args()
    if min(args.batch, args.val_batch) < 1:
        parser.error('batch sizes must be positive')
    run_queue(args)


if __name__ == '__main__':
    main()
