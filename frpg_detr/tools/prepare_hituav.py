"""Validate HIT-UAV and create standard COCO copies without changing source data."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

from PIL import Image


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = Path(__file__).resolve().parents[2]
    source = root / 'datasets' / 'normal_json'
    output = source / 'coco_5class'
    output.mkdir(exist_ok=True)
    report = {'protocol': 'official splits; horizontal boxes; no class merging',
              'dontcare': 'included',
              'splits': {}}
    split_names = {}
    for split, expected in [('train', 2029), ('val', 290), ('test', 579)]:
        src_file = source / 'annotations' / f'{split}.json'
        raw = json.loads(src_file.read_text(encoding='utf-8'))
        categories = sorted(raw['categories'], key=lambda category: category['id'])
        id_map = {c['id']: i for i, c in enumerate(categories)}
        converted_categories = [{**c, 'id': id_map[c['id']]} for c in categories]
        if report.setdefault('categories', converted_categories) != converted_categories:
            raise ValueError(f'{split}: category mapping differs across HIT-UAV splits')
        images = []
        names = set()
        for item in raw['images']:
            item = dict(item)
            item['file_name'] = item.pop('filename') if 'filename' in item else item['file_name']
            name = item['file_name']
            assert name not in names, (split, 'duplicate image', name)
            names.add(name)
            with Image.open(source / split / name) as im:
                assert im.size == (item['width'], item['height']), (split, name, im.size)
                im.verify()
            images.append(item)
        assert len(images) == expected, (split, len(images), expected)
        split_names[split] = names
        image_by_id = {i['id']: i for i in images}
        assert len(image_by_id) == len(images)
        annotations = []
        excluded = collections.Counter()
        clipped = 0
        seen_ids = set()
        for item in raw.get('annotations', raw.get('annotation', [])):
            assert item['id'] not in seen_ids, (split, 'duplicate annotation id')
            seen_ids.add(item['id'])
            image = image_by_id[item['image_id']]
            if item['category_id'] not in id_map:
                excluded[str(item['category_id'])] += 1
                continue
            x, y, w, h = map(float, item['bbox'])
            assert all(math.isfinite(v) for v in (x, y, w, h)) and w > 0 and h > 0, item
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(image['width'], x + w), min(image['height'], y + h)
            assert x2 > x1 and y2 > y1, item
            bbox = [x1, y1, x2 - x1, y2 - y1]
            clipped += bbox != [x, y, w, h]
            ann = {**item, 'bbox': bbox, 'area': bbox[2] * bbox[3],
                   'iscrowd': int(item.get('iscrowd', 0)), 'category_id': id_map[item['category_id']]}
            annotations.append(ann)
        coco = {k: raw[k] for k in ('info', 'licenses') if k in raw}
        coco.update(images=images, annotations=annotations, categories=report['categories'])
        target = output / f'{split}.json'
        target.write_text(json.dumps(coco), encoding='utf-8')
        # A small end-to-end check uses only train/val; test is reserved until training finishes.
        if split in ('train', 'val'):
            representative = {}
            for ann in annotations:
                if not ann['iscrowd']:
                    representative.setdefault(ann['category_id'], ann['image_id'])
            smoke_ids = list(dict.fromkeys([*representative.values(), *image_by_id]))[:16]
            smoke_id_set = set(smoke_ids)
            small = {**coco, 'images': [image_by_id[i] for i in smoke_ids]}
            small['annotations'] = [a for a in annotations if a['image_id'] in smoke_id_set]
            (output / f'{split}_smoke.json').write_text(json.dumps(small), encoding='utf-8')
        report['splits'][split] = {
            'images': len(images), 'annotations': len(annotations), 'excluded': dict(excluded),
            'clipped_boxes': clipped,
            'class_counts': dict(collections.Counter(a['category_id'] for a in annotations)),
            'source_sha256': hashlib.sha256(src_file.read_bytes()).hexdigest(),
            'converted_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert not split_names[a] & split_names[b], (a, b, 'overlapping filenames')
    report_path = output / 'dataset_report.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
