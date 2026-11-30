"""Measure the matched five-class HIT-UAV single-module runs and their E0 control."""

import argparse
import json
import os
import random
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode
from torchvision.transforms import functional as transforms

from run_hituav5_abc import (
    CODE, DATA, EPOCHS, INITIAL, OUTPUT, ROOT, VARIANT_SUFFIX, file_hash,
    validate_data, variant_output, write_json,
)


VARIANTS = {'E0': 'e0_feature_query', 'A': 'a_feature_query',
            'B': 'b_feature_query', 'C': 'c_feature_query'}
DESTINATION = OUTPUT / 'hituav5_v1_abc_single_module_queue'
IMAGE_ROOT = DATA.parent / 'test'
INPUT_SHAPE = (1, 3, 640, 640)
CONFIDENCE = 0.50
IOU = 0.50
MAX_DETECTIONS = 100
EVAL_BATCH = 16
SPEED_IMAGES = 48
WARMUP = 100
ITERATIONS = 300


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_run(variant, config, annotation_hashes, initializer_hash):
    run = variant_output(variant) / 'formal'
    checkpoint = run / 'model/best.pth'
    recipe_path, summary_path = run / 'recipe.json', run / 'summary.json'
    if not all(path.is_file() for path in (checkpoint, recipe_path, summary_path)):
        raise ValueError(f'Expected a completed formal run for {variant}: {run}')
    recipe, summary = read_json(recipe_path), read_json(summary_path)
    expected = {'stage': 'formal', 'batch': 12, 'validation_batch': EVAL_BATCH,
                'seed': 0, 'epochs': EPOCHS, 'variant': variant,
                'annotation_sha256': annotation_hashes, 'initializer_sha256': initializer_hash,
                'config_sha256': file_hash(config)}
    if any(recipe.get(key) != value for key, value in expected.items()) or summary['epochs_completed'] != EPOCHS:
        raise ValueError(f'Unexpected training recipe or incomplete epoch log for {variant}: {recipe_path}')
    return checkpoint, summary, recipe


def image_tensor(record):
    size = list(INPUT_SHAPE[-2:])
    with Image.open(IMAGE_ROOT / record['file_name']) as image:
        resized = transforms.resize(image.convert('RGB'), size)
        return transforms.pil_to_tensor(resized).float().div_(255)


def complexity(model, inputs):
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        model(inputs)
    return {'parameters': sum(p.numel() for p in model.parameters()),
            'gflops': counter.get_total_flops() / 1e9,
            'flops_by_operator': {str(op): count for op, count in counter.get_flop_counts()['Global'].items()}}


def test_detections(model, postprocessor, images):
    detections = []
    device = next(model.parameters()).device
    for offset in range(0, len(images), EVAL_BATCH):
        batch = images[offset:offset + EVAL_BATCH]
        inputs = torch.stack([image_tensor(image) for image in batch]).to(device)
        sizes = torch.tensor([[image['width'], image['height']] for image in batch], device=device)
        results = postprocessor(model(inputs), sizes)
        scores, labels, boxes = [torch.stack([r[key] for r in results]).cpu()
                                 for key in ('scores', 'labels', 'boxes')]
        boxes[..., 2:] -= boxes[..., :2]
        for image, image_scores, image_labels, image_boxes in zip(batch, scores, labels, boxes):
            keep = image_scores >= CONFIDENCE
            for box, label, score in zip(image_boxes[keep].tolist(), image_labels[keep].tolist(),
                                         image_scores[keep].tolist()):
                detections.append({'image_id': image['id'], 'category_id': label, 'bbox': box, 'score': score})
    return detections


def precision_recall(ground_truth, detections):
    if detections:
        predicted = ground_truth.loadRes(detections)
    else:
        predicted = COCO()
        predicted.dataset = {key: ground_truth.dataset[key] for key in ('images', 'categories')}
        predicted.dataset['annotations'] = []
        predicted.createIndex()
    evaluation = COCOeval(ground_truth, predicted, 'bbox')
    evaluation.params.iouThrs = np.array([IOU])
    evaluation.params.maxDets = [MAX_DETECTIONS]
    evaluation.params.areaRng = [evaluation.params.areaRng[0]]
    evaluation.params.areaRngLbl = ['all']
    evaluation.evaluate()

    by_class = []
    image_count = len(evaluation.params.imgIds)
    for index, category in enumerate(evaluation.params.catIds):
        rows = [row for row in evaluation.evalImgs[index * image_count:(index + 1) * image_count]
                if row is not None]
        tp = sum(int(((row['dtMatches'][0] > 0) & ~row['dtIgnore'][0]).sum()) for row in rows)
        fp = sum(int(((row['dtMatches'][0] == 0) & ~row['dtIgnore'][0]).sum()) for row in rows)
        gt = sum(int((~row['gtIgnore'].astype(bool)).sum()) for row in rows)
        by_class.append({'class': ground_truth.cats[category]['name'], 'tp': tp, 'fp': fp, 'fn': gt - tp,
                         'precision': tp / (tp + fp) if tp + fp else 0.0,
                         'recall': tp / gt if gt else 0.0})
    return {'precision': float(np.mean([row['precision'] for row in by_class])),
            'recall': float(np.mean([row['recall'] for row in by_class])), 'by_class': by_class}


def benchmark(models, images):
    indices = np.random.default_rng(0).choice(len(images), SPEED_IMAGES, replace=False)
    inputs = torch.stack([image_tensor(images[index]) for index in indices]).cuda().split(1)
    torch.cuda.synchronize()
    timings = {label: [] for label in models}
    rng = random.Random(0)
    order = list(models)
    for index in range(WARMUP + ITERATIONS):
        rng.shuffle(order)
        batch = inputs[index % len(inputs)]
        for label in order:
            start = perf_counter()
            models[label](batch)
            torch.cuda.synchronize()
            if index >= WARMUP:
                timings[label].append((perf_counter() - start) * 1000)

    results = {}
    for label, values in timings.items():
        latency = float(np.mean(values))
        results[label] = {'latency_ms': latency, 'fps': 1000 / latency,
                          'p50_ms': float(np.median(values)), 'p95_ms': float(np.quantile(values, 0.95))}
    return results


def markdown(report):
    protocol = report['protocol']
    rows = ['# HIT-UAV 单模块消融', '']
    if report['complexity_only']:
        rows.extend(['已测量模型结构的 Params 和 GFLOPs。P、R、FPS 和 Times 待正式训练及测试后汇总。', ''])
    else:
        rows.extend(['各组使用五类官方划分，640×640 输入，训练 120 轮，训练／验证 batch 12／16，'
                     'seed 0，同一 COCO 初始化，启用 AMP 和 EMA。按验证集 AP50:95 选择最佳 EMA。',
                     ''])
    rows += ['| 模型 | P (%) | R (%) | Params (M) | GFLOPs | FPS | Times (ms/张) | AP50 (%) | AP50:95 (%) |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for label, record in report['models'].items():
        name = 'Baseline' if label == 'E0' else f'Baseline+{label}'
        params = record['complexity']['parameters'] / 1e6
        flops = record['complexity']['gflops']
        if report['complexity_only']:
            rows.append(f'| {name} | — | — | {params:.4f} | {flops:.4f} | — | — | — | — |')
        else:
            pr, speed = record['precision_recall'], record['speed']
            rows.append(f'| {name} | {100 * pr["precision"]:.2f} | {100 * pr["recall"]:.2f} | '
                        f'{params:.4f} | {flops:.4f} | {speed["fps"]:.2f} | {speed["latency_ms"]:.2f} | '
                        f'{100 * record["test_ap50"]:.2f} | {100 * record["test_ap50_95"]:.2f} |')
    rows += ['', 'Params 为模型总参数数。GFLOPs 由 PyTorch FlopCounterMode 在 batch 1、640×640 '
             '输入上统计卷积和矩阵运算，1 MAC = 2 FLOPs。']
    if not report['complexity_only']:
        rows += ['', 'P 和 R 在 579 张测试图像上计算，置信度 ≥ 0.50，IoU = 0.50，'
                 '每图每类最多 100 个检测，五类等权平均。', '',
                 f'速度测试使用 {protocol["gpu"]} 和 PyTorch {protocol["pytorch"]}，FP32，关闭 TF32，'
                 f'batch 1。各组使用相同的 {SPEED_IMAGES} 张测试图像，预热 {WARMUP} 次并计时 {ITERATIONS} 次。'
                 '每轮打乱模型顺序。Times 为输入已在 GPU 时同步测得的平均模型前向延迟，FPS = 1000 / Times。']
    return '\n'.join(rows) + '\n'


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--complexity-only', action='store_true', help='Measure Params and GFLOPs on CPU')
    args = parser.parse_args()
    if not args.complexity_only and not torch.cuda.is_available():
        parser.error('CUDA is needed to benchmark the trained checkpoints. Use --complexity-only for CPU.')

    sys.path.insert(0, str(CODE))
    os.chdir(CODE)
    from src.core import YAMLConfig

    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cpu' if args.complexity_only else 'cuda')
    protocol = {'pytorch': torch.__version__, 'dtype': 'FP32, TF32 disabled', 'input_shape': INPUT_SHAPE,
                'gflops_scope': 'PyTorch FlopCounterMode with math SDPA, 1 MAC = 2 FLOPs',
                'complexity_device': str(device)}
    report = {'complexity_only': args.complexity_only, 'protocol': protocol, 'models': {}}
    if not args.complexity_only:
        annotations = validate_data()
        initializer = file_hash(INITIAL)
        ground_truth = COCO(str(DATA / 'test.json'))
        images = list(ground_truth.imgs.values())
        protocol.update(gpu=torch.cuda.get_device_name(), annotation_sha256=annotations, initializer_sha256=initializer,
                        test_images=len(images), confidence=CONFIDENCE, iou=IOU,
                        max_detections_per_class_per_image=MAX_DETECTIONS, averaging='class macro',
                        speed_images=SPEED_IMAGES, speed_warmup=WARMUP, speed_iterations=ITERATIONS, speed_seed=0,
                        speed_scope='batch 1 synchronized model forward with GPU-resident inputs')
    models = {}
    dummy = torch.rand(INPUT_SHAPE, device=device)
    for label, variant in VARIANTS.items():
        config = ROOT / f'training/configs/rtdetr_r18_hituav_5class_abc{VARIANT_SUFFIX[variant]}.yml'
        cfg = YAMLConfig(str(config))
        model = cfg.model.eval().to(device)
        record = report['models'][label] = {'variant': variant, 'config': str(config)}
        if not args.complexity_only:
            checkpoint, summary, recipe = load_run(variant, config, annotations, initializer)
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if state['last_epoch'] + 1 != summary['best_epoch']:
                raise ValueError(f'Best EMA epoch does not match the formal summary for {variant}')
            model.load_state_dict(state['ema']['module'], strict=True)
            del state
            record.update(checkpoint=str(checkpoint), checkpoint_sha256=file_hash(checkpoint), recipe=recipe,
                          best_epoch=summary['best_epoch'], test_ap50=summary['test_ap50'],
                          test_ap50_95=summary['test_ap50_95'])
            results = test_detections(model, cfg.postprocessor.eval().to(device), images)
            record['precision_recall'] = precision_recall(ground_truth, results)
            models[label] = model
        record['complexity'] = complexity(model, dummy)

    if models:
        for label, speed in benchmark(models, images).items():
            report['models'][label]['speed'] = speed
    DESTINATION.mkdir(parents=True, exist_ok=True)
    json_name, markdown_name = ('complexity.json', 'COMPLEXITY.md') if args.complexity_only else ('metrics.json', 'REPORT.md')
    write_json(DESTINATION / json_name, report)
    (DESTINATION / markdown_name).write_text(markdown(report), encoding='utf-8')
    print(DESTINATION / json_name)
    print(DESTINATION / markdown_name)


if __name__ == '__main__':
    main()
