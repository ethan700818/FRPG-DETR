"""Profile one DroneVehicle variant and batch in a fresh CUDA process."""

import argparse
import gc
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from run_dronevehicle_ir_hbb import CONFIG, training_overrides
from run_hituav5_abc import CODE, write_json


def profile(args):
    sys.path.insert(0, str(CODE))
    os.chdir(CODE)
    from src.core import YAMLConfig
    from src.core.yaml_utils import parse_cli
    from src.solver._solver import BaseSolver

    torch.set_num_threads(4)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    overrides = parse_cli(training_overrides(args.variant, args.data, args.batch, args.batch))
    cfg = YAMLConfig(str(CONFIG), **overrides,
                     tuning=str(args.weights), device='cuda',
                     output_dir=str(args.result.parent), summary_dir=None)
    solver = BaseSolver(cfg)
    solver._setup()
    model = solver.model
    record = {'variant': args.variant, 'phase': args.phase, 'batch': args.batch}
    torch.cuda.reset_peak_memory_stats()
    times = []

    if args.phase == 'eval':
        model.eval()
        loader = cfg.val_dataloader
        order = np.random.default_rng(0).choice(len(loader.dataset), args.batch, replace=False)
        images, targets = loader.collate_fn([loader.dataset[i] for i in order])
        with torch.inference_mode():
            for _ in range(3):
                start = time.perf_counter()
                sizes = torch.stack([item['orig_size'] for item in targets]).cuda()
                solver.postprocessor(model(images.cuda()), sizes)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
    else:
        loader = cfg.train_dataloader
        dataset = loader.dataset
        dense = sorted(range(len(dataset)), key=lambda i: len(dataset.coco.imgToAnns[dataset.ids[i]]),
                       reverse=True)[:min(4, args.batch)]
        rng = np.random.default_rng(0)
        routine = rng.choice(len(dataset), args.batch, replace=False).tolist()
        remainder = rng.choice(np.setdiff1d(np.arange(len(dataset)), dense),
                               args.batch - len(dense), replace=False).tolist()
        optimizer = cfg.optimizer
        scaler = solver.scaler
        model.train()
        max_gt, sum_gt, backoffs = 0, 0, 0
        for epoch, indices in ((119, dense + remainder), (0, routine)):
            loader.set_epoch(epoch)
            images, targets = loader.collate_fn([dataset[i] for i in indices])
            max_gt = max(max_gt, max(len(row['labels']) for row in targets))
            sum_gt = max(sum_gt, sum(len(row['labels']) for row in targets))
            images = images.cuda()
            targets = [{k: v.cuda() for k, v in row.items()} for row in targets]
            effective = 0
            for step in range(12):
                start = time.perf_counter()
                optimizer.zero_grad()
                with torch.autocast(device_type='cuda'):
                    outputs = model(images, targets=targets)
                with torch.autocast(device_type='cuda', enabled=False):
                    losses = solver.criterion(outputs, targets, epoch=epoch, step=step, global_step=step)
                    loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                scaler.scale(loss).backward()
                if cfg.clip_max_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_max_norm)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                solver.ema.update(model)
                del outputs, losses, loss
                torch.cuda.synchronize()
                if scaler.get_scale() < scale:
                    backoffs += 1
                else:
                    times.append(time.perf_counter() - start)
                    effective += 1
                    if effective == 3:
                        break
            if effective < 3:
                raise RuntimeError('Fewer than three effective AMP updates in a trial batch')
            del images, targets
            gc.collect()
        record.update(max_gt_per_image=max_gt, max_boxes_per_batch=sum_gt, amp_backoffs=backoffs)

    free, total = torch.cuda.mem_get_info()
    record.update(passed=True, peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                  free_mib=round(free / 2**20), total_mib=round(total / 2**20),
                  images_per_second=round(args.batch * (len(times) - 1) / sum(times[1:]), 2))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', default='abc', choices=('baseline', 'abc', 'ab', 'bc', 'ac'))
    parser.add_argument('--phase', required=True, choices=('train', 'eval'))
    parser.add_argument('--batch', required=True, type=int)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--result', required=True, type=Path)
    args = parser.parse_args()
    for name in ('data', 'weights', 'result'):
        setattr(args, name, getattr(args, name).resolve())
    args.result.parent.mkdir(parents=True, exist_ok=True)
    try:
        record = profile(args)
    except Exception as exc:
        write_json(args.result, {'passed': False, 'batch': args.batch, 'phase': args.phase,
                                 'variant': args.variant, 'error': str(exc)})
        raise
    write_json(args.result, record)
    print(record, flush=True)


if __name__ == '__main__':
    main()
