# Training and evaluation

See the main README for [environment setup](../../README.md#environment), [COCO initialization](../../README.md#coco-initialization), and the [HIT-UAV](../../README.md#hit-uav) and [DroneVehicle IR](../../README.md#dronevehicle-ir) recipes.

- [`prepare_hituav.py`](prepare_hituav.py) validates the official splits and generates COCO annotations. The five-class annotations include `DontCare`.
- [`run_baseline.py`](run_baseline.py) trains or smoke-tests the standalone RT-DETR-R18 HIT-UAV baseline. To compare E0 with FRPG-DETR under a common recipe, use [`run_hituav5_abc.py`](run_hituav5_abc.py) with `--variant e0_feature_query` instead.
- [`report_hituav5_single_modules.py`](report_hituav5_single_modules.py) reports metrics for E0, A, B, and C. [`analyze_hituav5_box_stages.py`](analyze_hituav5_box_stages.py) analyzes localization at query initialization and after each decoder layer.
- [`run_dronevehicle_ir_hbb.py`](run_dronevehicle_ir_hbb.py) trains and evaluates the DroneVehicle ablation queue. [`profile_dronevehicle_ir_hbb.py`](profile_dronevehicle_ir_hbb.py) measures memory for a train or evaluation batch.
