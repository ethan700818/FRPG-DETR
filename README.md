# FRPG-DETR

**Frequency-Aware Feature Refinement and Pattern-Guided Queries for UAV Infrared Object Detection**

FRPG-DETR is an end-to-end detector for aerial infrared imagery. It builds on the first-generation RT-DETR-R18 with a ResNet-18-D backbone, a hybrid encoder, and a three-layer decoder. This repository includes the model, training recipes, ablation configurations, and evaluation tools for horizontal bounding boxes (HBBs) on HIT-UAV and DroneVehicle infrared images.

## Model

| Module | What it does |
| --- | --- |
| **A · Adaptive Wavelet Refinement (AWR)** | Uses low-frequency context to recalibrate Haar subbands, then combines the reconstructed frequency features with spatial filtering in a residual branch. [Implementation](frpg_detr/src/nn/backbone/adaptive_wavelet.py) |
| **B · Cross-Scale Local Attention (CSLA)** | Uses the fine-scale feature, upsampled coarse feature, and their absolute difference to weight 17 coarse-scale neighbors. A learned residual gain combines local aggregation with nearest-neighbor upsampling. [Implementation](frpg_detr/src/zoo/rtdetr/ccff_local_attender.py) |
| **C · Pattern-Guided Query Selection (PGQS)** | Conditions mixtures of 50 learned patterns on appearance, box geometry, and pyramid level. It refines and reranks up to 1,000 encoder candidates before selecting 300 decoder queries. [Implementation](frpg_detr/src/zoo/rtdetr/pattern_query_selection.py) |

## Repository layout

The `frpg_detr/` directory follows the RT-DETR PyTorch layout. [Upstream directory](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetr_pytorch)

```text
frpg_detr/
├── configs/
│   ├── frpg_detr/    # HIT-UAV and DroneVehicle IR recipes
│   ├── dataset/     # Shared dataset defaults
│   ├── rtdetr/      # RT-DETR-R18 base recipe
│   ├── rtdetrv2/    # Shared dataloader settings
│   └── runtime.yml
├── src/             # Model, data pipeline, and training engine
├── tools/           # Data preparation, training, and evaluation commands
├── tests/
└── requirements.txt
```

Run the [tools](frpg_detr/tools/README.md) from the repository root. Place local data and weights in `datasets/` and `weights/`. HIT-UAV runners write to `training/output/`.

## Environment

Use Python 3.12 and Git. The training runners use one NVIDIA GPU. The installation below uses PyTorch 2.8.0, torchvision 0.23.0, and CUDA 12.6 wheels. The DroneVehicle runner uses Linux file locking. [Official PyTorch wheel variants](https://pytorch.org/get-started/previous-versions/)

```bash
git clone https://github.com/ethan700818/FRPG-DETR.git
cd FRPG-DETR
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r frpg_detr/requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

On Windows, activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell. For CPU checks, install the same PyTorch and torchvision versions with `--index-url https://download.pytorch.org/whl/cpu`.

## COCO initialization

Download the official RT-DETR-R18 COCO checkpoint. Both training runners use it to initialize the model and adapt the class-dependent layers to the target dataset. [Checkpoint source](https://github.com/lyuwenyu/storage/releases/tag/v0.1)

```bash
mkdir -p weights
curl -fL https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth \
  -o weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth
python -c "import hashlib; f=open('weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth','rb'); print(hashlib.file_digest(f,'sha256').hexdigest())"
```

Expected SHA-256 is `3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0`.

## HIT-UAV

Download the standard HBB annotations and infrared images. Place the original data as shown below. The preparation script writes COCO JSON files to `datasets/normal_json/coco_5class/` and retains the official train, validation, and test splits of 2,029, 290, and 579 images. It uses category IDs 0–4 for `Person`, `Car`, `Bicycle`, `OtherVehicle`, and `DontCare`, with `DontCare` included in training and evaluation. [Official HIT-UAV dataset](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset)

```text
datasets/normal_json/
├── annotations/
│   ├── train.json
│   ├── val.json
│   └── test.json
├── train/
├── val/
└── test/
```

Run these commands from the repository root. The first training command is a short GPU check on 16 training and 16 validation images. The formal runner uses 640 × 640 inputs, 120 epochs, seed 0, AMP, and EMA. It selects the best EMA checkpoint by validation COCO AP at IoU 0.50–0.95 and evaluates it on the held-out test split.

```bash
python frpg_detr/tools/prepare_hituav.py
python -u frpg_detr/tools/run_baseline.py --smoke
python -u frpg_detr/tools/run_hituav5_abc.py formal --variant feature_query --batch 12 --val-batch 16
```

| Run | `--variant` |
| --- | --- |
| E0 (RT-DETR-R18) | `e0_feature_query` |
| A / B / C | `a_feature_query` / `b_feature_query` / `c_feature_query` |
| AB / AC / BC | `ab_feature_query` / `ac_feature_query` / `bc_feature_query` |
| ABC (FRPG-DETR) | `feature_query` |

Runs write to `training/output/hituav5_v1_abc_*/formal/`. To continue an interrupted run, use the original Git revision and arguments with `--resume`. The following commands train the single-module ablations and report test precision, recall, model size, GFLOPs, FPS, and forward latency. The report uses the formal E0 run, which can be trained separately with `--variant e0_feature_query`.

```bash
python -u frpg_detr/tools/run_hituav5_abc.py single-module-queue --batch 12 --val-batch 16
python frpg_detr/tools/report_hituav5_single_modules.py
```

Add `--complexity-only` to the report command to measure parameters and GFLOPs on CPU without data or checkpoints.

## DroneVehicle IR

Use the infrared images from the official dataset splits (17,990 train, 1,469 validation, and 8,980 test images). Crop the 100-pixel border from the original 840 × 712 images. Convert each oriented polygon into its axis-aligned envelope, subtract the border offset, and clip the box to the 640 × 512 image. Write COCO HBB annotations with `[x, y, width, height]` boxes and omit boxes with zero area. The public training runner consumes the converted files. [Official DroneVehicle dataset](https://github.com/VisDrone/DroneVehicle)

```text
datasets/DroneVehicle_IR_HBB/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── annotations/
    ├── train.json
    ├── val.json
    └── test.json
```

In each COCO JSON, `file_name` is relative to its split's image directory. Use IDs 0–4 for `car`, `truck`, `bus`, `van`, and `freight_car`. Normalize source aliases such as `feright car`, `feright_car`, and `feright` to `freight_car`. The reference conversion retained all images and excluded annotations with only a point, an unknown class, or a box of zero area after clipping.

The Linux runner trains E0, ABC, AB, BC, and AC in sequence and tests each validation-selected EMA checkpoint. The example uses the original RTX 4090 D batch sizes. Adjust both sizes for available GPU memory and keep them fixed across variants.

```bash
ulimit -n 32768
python -u frpg_detr/tools/run_dronevehicle_ir_hbb.py \
  --data datasets/DroneVehicle_IR_HBB \
  --weights weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth \
  --output training/output/dronevehicle_ir_hbb \
  --batch 48 --val-batch 208 \
  --source-revision "$(git rev-parse HEAD)"
```

Find the per-variant metrics in `summary.json` within each run directory. To resume the queue, use the original arguments and append `--resume`.

## Tests

Run the model, configuration, checkpoint, and ablation queue tests with either CPU or CUDA wheels.

```bash
python -m pip install pytest==7.4.4
python -m pytest -q frpg_detr/tests
```

## Acknowledgements

The model uses [RT-DETR](https://github.com/lyuwenyu/RT-DETR). The upstream license covers the adapted trainer and bundled base configurations. [Apache 2.0 license](frpg_detr/LICENSE.RT-DETR)
