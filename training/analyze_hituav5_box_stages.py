"""Trace RT-DETR v1 query boxes on the official five-class HIT-UAV validation set."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torchvision.ops import box_convert, box_iou

from run_hituav5_abc import CLASSES, CODE, OUTPUT, ROOT, validate_data, variant_output, write_json


CONFIGS = ROOT / "training/configs"
ANALYSIS = variant_output("ac_feature_query") / "box_stage_analysis"
STAGES = ("initial", "decoder_1", "decoder_2", "decoder_3")
THRESHOLDS = (0.50, 0.75, 0.90)
MODELS = {
    "r18": (CONFIGS / "rtdetr_r18_hituav_5class.yml",
            OUTPUT / "baseline_r18_5class/model/best.pth"),
    "abc": (CONFIGS / "rtdetr_r18_hituav_5class_abc_feature_query.yml",
            variant_output("feature_query") / "formal/model/best.pth"),
    "ac": (CONFIGS / "rtdetr_r18_hituav_5class_abc_ac_feature_query.yml",
           variant_output("ac_feature_query") / "formal/model/best.pth"),
}


def match(iou, threshold, admissible=None):
    valid = iou >= threshold
    if admissible is not None:
        valid &= admissible
    # First maximize the number of valid matches, then maximize their IoU.
    weights = np.where(valid, iou + iou.shape[1] + 1, 0)
    queries, targets = linear_sum_assignment(weights, maximize=True)
    keep = valid[queries, targets]
    return queries[keep], targets[keep]


def summarize(rows):
    result = {}
    for i, name in enumerate(STAGES):
        covered = np.asarray([r["coverage"][i] for r in rows], dtype=bool)
        pairs = [r["track"][i] for r in rows if r["track"] is not None]
        stats = {
            "unique_coverage": {str(t): int(covered[:, j].sum()) if len(rows) else 0
                                for j, t in enumerate(THRESHOLDS)},
            "n_final_matched_tracks": len(pairs),
        }
        if pairs:
            stats.update(
                mean_iou=float(np.mean([p["iou"] for p in pairs])),
                median_abs_center_xy_px=np.median(
                    np.abs([p["center_xy_px"] for p in pairs]), axis=0
                ).tolist(),
                median_abs_size_wh_pct=np.median(
                    np.abs([p["size_wh_pct"] for p in pairs]), axis=0
                ).tolist(),
                n_tracks_at_iou_75=sum(p["iou"] >= .75 for p in pairs),
            )
        result[name] = stats
    return {"n_gt": len(rows), "stages": result}


def trace_image(stage_boxes, predicted, annotations, image, scale):
    labels = np.array([a["category_id"] for a in annotations])
    raw_gt = torch.tensor([a["bbox"] for a in annotations], dtype=torch.float32)
    size = torch.tensor([image["width"], image["height"]], dtype=torch.float32)
    gt = box_convert(raw_gt / size.repeat(2), "xywh", "cxcywh")
    gt_xyxy = box_convert(gt, "cxcywh", "xyxy")
    ious = [box_iou(box_convert(boxes, "cxcywh", "xyxy"), gt_xyxy).numpy()
            for boxes in stage_boxes]
    coverage = np.zeros((len(annotations), len(STAGES), len(THRESHOLDS)), dtype=bool)
    for stage, iou in enumerate(ious):
        for j, threshold in enumerate(THRESHOLDS):
            _, targets = match(iou, threshold)
            coverage[targets, stage, j] = True

    qs, gts = match(ious[-1], .50, predicted[:, None] == labels[None, :])
    final_matches = dict(zip(gts.tolist(), qs.tolist()))
    for i, annotation in enumerate(annotations):
        side = float((gt[i, 2:] * scale).prod().sqrt())
        query = final_matches.get(i)
        trajectory = None
        if query is not None:
            trajectory = []
            for boxes, iou in zip(stage_boxes, ious):
                box = boxes[query]
                diff = box - gt[i]
                trajectory.append({
                    "iou": float(iou[query, i]),
                    "center_xy_px": (diff[:2] * scale).tolist(),
                    "size_wh_pct": (100 * diff[2:] / gt[i, 2:]).tolist(),
                    "bbox_xywh_original": (box_convert(box, "cxcywh", "xywh") * size.repeat(2)).tolist(),
                })
        yield {
            "image_id": image["id"], "file_name": image["file_name"],
            "annotation_id": annotation["id"], "category": CLASSES[labels[i]],
            "bbox_xywh_original": annotation["bbox"],
            "input_side": side, "coverage": coverage[i].tolist(),
            "query_index": query, "track": trajectory,
        }


@torch.inference_mode()
def analyze(key, val_hash):
    from src.core import YAMLConfig

    config, checkpoint = MODELS[key]
    cfg = YAMLConfig(str(config), val_dataloader={"total_batch_size": 16, "num_workers": 0})
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
    epoch = int(snapshot["last_epoch"]) + 1
    model = cfg.model
    model.load_state_dict(snapshot["ema"]["module"], strict=True)
    del snapshot
    model.cuda().eval()
    decoder = model.decoder.decoder
    if len(decoder.layers) != 3 or decoder.eval_idx != 2:
        raise ValueError("Expected all three v1 decoder layers in normal evaluation mode")

    evaluator = cfg.evaluator
    evaluator.cleanup()
    postprocessor = cfg.postprocessor.cuda()
    coco = evaluator.coco_gt
    refs, rows, seen = [], [], set()

    def capture_reference(module, args):
        refs.append(args[1].squeeze(2).detach())

    with ExitStack() as hooks:
        for layer in decoder.layers:
            handle = layer.register_forward_pre_hook(capture_reference)
            hooks.callback(handle.remove)
        for images, targets in cfg.val_dataloader:
            refs.clear()
            height, width = images.shape[-2:]
            scale = torch.tensor([width, height], dtype=torch.float32)
            output = model(images.cuda())
            stage_boxes = torch.stack([*refs, output["pred_boxes"]]).cpu()
            if stage_boxes.shape != (len(STAGES), len(images), 300, 4):
                raise ValueError(f"Unexpected query trajectory shape {stage_boxes.shape}")
            predicted = output["pred_logits"].argmax(-1).cpu().numpy()
            orig_sizes = torch.stack([t["orig_size"] for t in targets]).cuda()
            image_ids = [int(t["image_id"].item()) for t in targets]
            evaluator.update(dict(zip(image_ids, postprocessor(output, orig_sizes))))
            for i, image_id in enumerate(image_ids):
                seen.add(image_id)
                anns = [a for a in coco.imgToAnns[image_id]
                        if not a.get("iscrowd") and not a.get("ignore")
                        and min(a["bbox"][2:]) > 0]
                if anns:
                    rows.extend(trace_image(stage_boxes[:, i], predicted[i], anns,
                                            coco.imgs[image_id], scale))
    if seen != set(coco.imgs) or len(seen) != 290 or len(rows) != 2460:
        raise ValueError(f"Unexpected validation coverage: {len(seen)} images, {len(rows)} boxes")
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.coco_eval["bbox"].stats
    persons = [r for r in rows if r["category"] == "Person"]
    slices = {"all": rows, "person_lt16": [r for r in persons if r["input_side"] < 16]}
    for name in CLASSES:
        slices[name] = [r for r in rows if r["category"] == name]
    for name, lo, hi in (("lt16", 0, 16), ("16_to_32", 16, 32), ("ge32", 32, float("inf"))):
        slices[name] = [r for r in rows if lo <= r["input_side"] < hi]
    return {
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "epoch": epoch, "validation_sha256": val_hash,
        "n_images": len(seen), "input_wh": [width, height],
        "validation_ap50_95": float(stats[0]), "validation_ap50": float(stats[1]),
        "validation_ap75": float(stats[2]),
        "geometry": {name: summarize(items) for name, items in slices.items()},
    }, rows


def compare_tracks(left, right):
    paths = [ANALYSIS / f"{model}_per_gt.json" for model in (left, right)]
    if not all(path.is_file() for path in paths):
        return
    a, b = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
    targets = {r["annotation_id"]: r for r in b}
    if set(targets) != {r["annotation_id"] for r in a}:
        raise ValueError("Stage reports use different validation annotations")
    pairs = [(r, targets[r["annotation_id"]]) for r in a
             if r["track"] is not None and targets[r["annotation_id"]]["track"] is not None]
    people = [(r, s) for r, s in pairs if r["category"] == "Person"]
    slices = {"all": pairs, "Person": people,
              "person_lt16": [(r, s) for r, s in people if r["input_side"] < 16]}
    comparison = {
        name: {left: summarize([r for r, _ in items]), right: summarize([s for _, s in items])}
        for name, items in slices.items()
    }
    write_json(ANALYSIS / f"{left}_vs_{right}_shared_tracks.json", comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    val_hash = validate_data()["val"]
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    torch.set_num_threads(4)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        report, rows = analyze(model, val_hash)
        write_json(ANALYSIS / f"{model}_per_gt.json", rows)
        write_json(ANALYSIS / f"{model}_summary.json", report)
        print(f"{model}: epoch {report['epoch']}, AP {report['validation_ap50_95']:.6f}", flush=True)
    compare_tracks("r18", "abc")
    compare_tracks("abc", "ac")


if __name__ == "__main__":
    main()
