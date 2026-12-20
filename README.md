# CNN vs Transformer Robustness to Corruption Investigation

Empirical comparison of **ResNet-18** (CNN) and **DeiT-Tiny** (Vision Transformer) under clean conditions and 15 ImageNet-C–style corruptions across 5 severity levels (75 corruption–level pairings), measuring both **top-1 accuracy** and **perturbation robustness** $P(f(\varepsilon(x)) = f(x))$.

## Project Structure

```text
CV_project/
├── datasets/
│   ├── __init__.py                # Dynamic loader forwarding **kw to get_dataset()
│   ├── base.py
│   ├── cifar10.py
│   ├── cifar10_blurred.py
│   ├── custom_folder.py
│   └── places365_small.py         # Places365-Small + 15 ImageNet-C–style corruptions (L1–5)
├── models/
│   ├── __init__.py
│   ├── base.py
│   ├── deit_tiny.py
│   └── resnet18.py
├── utils/
│   ├── __init__.py
│   ├── attention_utils.py
│   └── gradcam_utils.py
├── run.py                         # Main train / single-condition eval script (Places365 + 15 corruptions)
├── eval.py                        # Full 75-pairing robustness & accuracy evaluator
├── plot_corruption_grid.py        # Visual contact sheet (15 corruptions x levels 1–5 on one sample)
├── plot_corruption_metrics.py     # Plots averaged + 15 per-corruption Accuracy vs. Robustness graphs
└── run_experiment.py              # Original CIFAR-10 / custom_folder runner (Grad-CAM & Attention Rollout)
```

> **Note on `datasets/__init__.py`:** `load_dataset_config` forwards `**kw` straight to each dataset's `get_dataset(...)`. On clean runs, `run.py` and `eval.py` pass `corruption=None, level=None`; if you run them against other dataset modules whose `get_dataset` signature does not accept `**kw` or those arguments, only forward `corruption`/`level` when a corruption is active.

---

## Implemented Corruptions (`places365_small.py`)

All 15 corruptions run purely in **PyTorch, torchvision, and Pillow** (no `imagecorruptions`, `cv2`, `scipy`, or ImageMagick required) on `[0, 1]` `(C, H, W)` tensors after `Resize(256)` → `CenterCrop(sz)` and before ImageNet normalization. Every transform is a top-level picklable class (safe for `num_workers > 0`) and uses PyTorch RNG for reproducible seeding.

| Category | Canonical Name | Accepted Alias | Stochastic? | Severity Range (Level 1 → Level 5) |
|---|---|---|---|---|
| **noise** | `gaussian_noise` | `noise` | Yes | std `0.08 → 0.38` |
| **noise** | `shot_noise` | — | Yes | Poisson scale `60.0 → 3.0` |
| **noise** | `impulse_noise` | — | Yes | salt-and-pepper fraction `0.03 → 0.27` |
| **blur** | `defocus_blur` | — | No | disk radius `3 → 10`, alias blur `0.1 → 0.5` |
| **blur** | `frosted_glass_blur` | `glass_blur` | Yes | sigma `0.7 → 1.5`, max delta `1 → 4`, iters `2, 1, 3, 2, 2` |
| **blur** | `motion_blur` | — | Yes | radius `10 → 20`, sigma `3.0 → 15.0` (random angle in `[-45°, 45°]`) |
| **blur** | `zoom_blur` | — | No | progressive zoom up to `1.10 → 1.30` |
| **weather** | `snow` | — | Yes | clumped motion-blurred snow streaks over desaturated scene |
| **weather** | `frost` | — | Yes | procedural multi-octave ridged crystalline overlay (`frost_weight 0.40 → 0.75`) |
| **weather** | `fog` | — | Yes | diamond-square plasma fractal (`scale 1.5 → 3.0`, `wibble_decay 2.0 → 1.4`) |
| **weather** | `brightness` | — | No | `adjust_brightness` multiplier `1.2 → 2.0` |
| **digital** | `contrast` | — | No | per-channel contrast multiplier `0.40 → 0.05` |
| **digital** | `elastic` | `elastic_transform` | Yes | affine + smoothed warp (`244` ImageNet-C schedule; see note below) |
| **digital** | `pixelate` | — | No | BOX down/upsample scale `0.60 → 0.25` |
| **digital** | `jpeg` | `jpeg_compression` | No | in-memory JPEG quality `25 → 7` |

*(Legacy `noise_level` and `brightness_level` keyword arguments remain supported in `places365_small.get_dataset`.)*

### Implementation Notes & Caveats

* **Places365-Small downloads:** `places365_small.py` automatically checks for `data_256_standard/` and `val_256/` under `--data-root` and sets `download=False` when already extracted (avoiding torchvision's extraction error on pre-existing folders).
* **Frost overlay:** Uses procedural multi-octave ridged crystalline noise instead of ImageNet-C's external `frost1.png–frost6.jpg` image files.
* **Brightness:** Uses multiplicative brightening (`1.2`–`2.0`) via `torchvision.transforms.functional.adjust_brightness` for reproducibility across earlier runs.
* **FFT acceleration:** Large convolution kernels (`kH * kW > 121`, e.g., severe motion/defocus blur and elastic smoothing) automatically switch to zero-phase FFT convolution.
* **Elastic non-monotonicity (ImageNet-C quirk):** `ELASTIC_LEVELS` follows the canonical ImageNet-C schedule (defined with a `244` reference factor for `224×224` images). Between Level 2 and Level 3, random affine amplitude drops 10× (`±48.8 px → ±4.88 px`), `alpha` drops `488.0 → 12.2`, and `sigma` drops `19.52 → 2.44`, shifting from large global warps (L1–L2) to fine ripples (L3–L5) so severity visibly drops at Level 3 before rising again through Level 5. If updating `_conv2d_per_channel` for Level 1 elastic smoothing, use `reflect` padding instead of `replicate` padding to avoid corner-pull artifacts when `sigma` approaches the image width.

---

## Training & Single-Condition Evaluation (`run.py`)

Trains a model (or evaluates a saved checkpoint with `--eval-only`) on a clean or single corrupted validation split. Defaults to `deit_tiny` on `places365_small` (365 classes, 36,500 val images).

### Usage Examples

```bash
# Finetune ResNet-18 on clean Places365-Small
python run.py --model resnet18 --dataset places365_small --data-root ./data --epochs 20 --pretrained

# Finetune DeiT-Tiny on clean Places365-Small
python run.py --model deit_tiny --dataset places365_small --data-root ./data --epochs 20 --pretrained

# Evaluate a saved checkpoint on a single corruption and severity level
python run.py \
  --model resnet18 \
  --dataset places365_small \
  --corruption frosted_glass_blur \
  --level 3 \
  --checkpoint ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
  --eval-only
```

### Full Args List (`run.py`)

```python
"--model", default="deit_tiny"
"--dataset", default="places365_small"
"--data-root", default="./data"
"--output-dir", default="./outputs"
"--epochs", type=int, default=20
"--batch-size", type=int, default=None
"--lr", type=float, default=None
"--pretrained", action="store_true"
"--corruption", type=str, default="none"          # "none", any of 15 canonical names, or alias
"--level", type=int, default=None                 # choices: [1, 2, 3, 4, 5]; required if corruption != "none"
"--save-path", type=str, default=None             # custom checkpoint output path
"--checkpoint", type=str, default=None            # saved checkpoint (.pth) to load
"--eval-only", action="store_true"                # skip training and run eval only
```

Outputs are written under `<output-dir>/<model>_<dataset>[_<corruption><level>]/`:
* `<prefix>_finetuned.pth` — saved checkpoint (`model_state_dict`, `model`, `dataset`, `epochs`)
* `<prefix>_accuracy_results.txt` — overall accuracy, per-class accuracy, and confusion matrix

---

## Full 75-Pairing Robustness Evaluation (`eval.py`)

Evaluates a saved checkpoint on the clean validation set and all **75 `(corruption, level)` pairings** (15 corruptions × levels 1–5) with strict sample alignment (`shuffle=False` + path/label verification). Computes:

* **Top-1 Accuracy (`accuracy_pct`)** and **Drop (`accuracy_drop_pp`)** = Clean Accuracy − Corrupted Accuracy
* **Perturbation Robustness:** $\mathbb{E}_{\varepsilon \sim \mathcal{E}}\!\left[P_{(x,y) \sim D}\big(f(\varepsilon(x)) = f(x)\big)\right]$ (`perturbation_robustness`, `perturbation_robustness_pct`)
* **Flip Rate (`flip_rate_pct`)** = $100 \times (1 - P(f(\varepsilon(x)) = f(x)))$

### Usage Examples

```bash
# Full 75-pairing evaluation (76 total val passes with --stochastic-trials 1)
python eval.py \
  --model resnet18 \
  --dataset places365_small \
  --data-root ./data \
  --checkpoint ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
  --output-dir ./outputs \
  --stochastic-trials 1

# Subset evaluation with multi-trial Monte Carlo averaging for stochastic corruptions
python eval.py \
  --model deit_tiny \
  --checkpoint ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
  --corruptions snow frost fog elastic \
  --levels 1 3 5 \
  --stochastic-trials 3
```

### Full Args List (`eval.py`)

```python
"--checkpoint", type=str, required=True           # saved finetuned checkpoint (.pth)
"--model", default="deit_tiny"
"--dataset", default="places365_small"
"--data-root", default="./data"
"--output-dir", default="./outputs"
"--batch-size", type=int, default=None
"--num-workers", type=int, default=2
"--corruptions", nargs="+", default=["all"]       # "all" or space-separated corruption names/aliases
"--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5]
"--stochastic-trials", "--noise-trials", type=int, default=1  # deterministic corruptions always run 1 pass
"--seed", type=int, default=42
```

### Outputs (`<output-dir>/<model>_<dataset>_robustness_eval/`)

* `summary_report.txt` — human-readable table with clean baseline, all 75 pairings, per-corruption means, 4 category means (`noise`, `blur`, `weather`, `digital`), and overall `mean_all_75`
* `summary_report.csv` — machine-readable summary (`corruption,category,level,stochastic,trials,correct,total,accuracy_pct,accuracy_drop_pp,perturbation_robustness,perturbation_robustness_pct,flip_rate_pct,acc_std_pp,robustness_std,report_file`)
* `reports/<model>_<dataset_tag>_report.txt` — per-pairing per-class accuracy, per-class robustness, and confusion matrix (indexed to preserve duplicate bare class names)

---

## Visualization & Plotting Scripts

### 1. Corruption Visual Grid (`plot_corruption_grid.py`)

Generates a portrait (`15×6`) or landscape (`6×15`) contact sheet showing a clean sample image alongside all 15 corruptions across severity levels 1–5 (using the same RNG seed across levels 1–5 of each corruption so only severity escalates).

```bash
# Default 15x6 portrait grid of validation index 0
python plot_corruption_grid.py --data-root ./data --output ./outputs/corruption_grid.png

# Pick a specific class sample and also export vector PDF
python plot_corruption_grid.py --class-name mountain --class-offset 3 --also-pdf

# Landscape 6x15 grid without title (for LaTeX figure* captions)
python plot_corruption_grid.py --index 42 --layout landscape --no-title --output ./outputs/corruption_grid.pdf

# Custom image file (bypasses dataset loading)
python plot_corruption_grid.py --image-path ./sample.jpg --output ./outputs/sample_grid.png
```

Key flags: `--dataset`, `--data-root`, `--image-size` (`224`), `--index` (`0`), `--class-name`, `--class-idx`, `--class-offset` (`0`), `--image-path`, `--layout {portrait,landscape}`, `--seed` (`42`), `--dpi` (`200`), `--no-title`, `--output`, `--also-pdf`.

### 2. Accuracy vs. Robustness Curves (`plot_corruption_metrics.py`)

Reads one or more `summary_report.csv` files and outputs:
* **`00_average_all_corruptions.{fmt}`** — unweighted average across all corruptions per severity level (with optional IQR or ±1 SD dispersion shading; rendered last after the individual plots and grid finish)
* **`01_gaussian_noise.{fmt}` … `15_jpeg.{fmt}`** — individual Accuracy (%) vs. Perturbation Robustness (%) curves
* **`all_15_corruptions_grid.{fmt}`** — combined `3×5` or `5×3` overview grid

Passing multiple CSVs produces per-model subfolders **and** a `comparison/` overlay folder comparing all models side-by-side (with clean accuracy appended to the legend).

```bash
# Single model (writes to ./outputs/plots/resnet18/)
python plot_corruption_metrics.py \
  --csv ./outputs/resnet18_places365_small_robustness_eval/summary_report.csv \
  --output-dir ./outputs/plots \
  --annotate --also-pdf

# Averaged plot only with +/-1 SD band
python plot_corruption_metrics.py \
  --csv ./outputs/resnet18_places365_small_robustness_eval/summary_report.csv \
  --output-dir ./outputs/plots \
  --avg-only --avg-spread std --also-pdf

# Multi-model comparison (writes resnet18/, deit_tiny/, and comparison/)
python plot_corruption_metrics.py \
  --csv "ResNet-18=./outputs/resnet18_places365_small_robustness_eval/summary_report.csv" \
        "DeiT-Tiny=./outputs/deit_tiny_places365_small_robustness_eval/summary_report.csv" \
  --output-dir ./outputs/plots \
  --layout both \
  --also-pdf
```

Key flags: `--csv` (required, optional `Label=` prefix), `--output-dir` (`./outputs/corruption_plots`), `--layout {per-model,overlay,both}`, `--no-clean`, `--auto-ylim`, `--annotate`, `--avg-spread {auto,none,iqr,std}` (`auto` = IQR on single-model, none on overlay), `--avg-only`, `--grid-shape {3x5,5x3}`, `--skip-grid`, `--format {png,pdf,svg}`, `--also-pdf`, `--dpi` (`200`).

---

## Current Baseline Summary (ResNet-18 on Places365-Small)

| Split / Category | Top-1 Accuracy | Drop (pp) | Perturb. Robustness | Flip Rate |
|---|---:|---:|---:|---:|
| Clean baseline (`36,500` val images) | 48.50% | 0.00 | 100.00% | 0.00% |
| `mean_cat_noise` (3 corruptions) | 10.29% | +38.21 | 14.38% | 85.62% |
| `mean_cat_blur` (4 corruptions) | 14.02% | +34.48 | 18.41% | 81.59% |
| `mean_cat_weather` (4 corruptions) | 18.17% | +30.33 | 28.05% | 71.95% |
| `mean_cat_digital` (4 corruptions) | 27.90% | +20.60 | 42.80% | 57.20% |
| **`mean_all_75`** | **18.08%** | **+30.42** | **26.68%** | **73.32%** |

*(Highest mean corruption: `brightness` at 42.69% acc / 71.56% robust; lowest: `snow` at 6.67% acc / 8.96% robust. DeiT-Tiny comparison pending.)*

---

## Legacy CIFAR-10 & Interpretability Runner (`run_experiment.py`)

All runs default to `--seed 42`; pretraining is available via `--pretrained` (recommended only for very small custom datasets — see **Using Custom Image Folder** below).

### Base Usage Examples

```bash
# DeiT-Tiny on clean CIFAR-10 (automatically resizes to 224x224 & runs Attention Rollout)
python run_experiment.py --model deit_tiny --dataset cifar10

# DeiT-Tiny on Gaussian-blurred CIFAR-10
python run_experiment.py --model deit_tiny --dataset cifar10_blurred

# ResNet-18 on clean CIFAR-10 (automatically uses 32x32 stem & runs Grad-CAM)
python run_experiment.py --model resnet18 --dataset cifar10

# ResNet-18 on Gaussian-blurred CIFAR-10
python run_experiment.py --model resnet18 --dataset cifar10_blurred
```

### Full Args List (`run_experiment.py`)

```python
"--model", default="deit_tiny"
"--dataset", default="cifar10"
"--data-root", default="./data"
"--output-dir", default="./outputs"
"--epochs", type=int, default=20
"--batch-size", type=int, default=None
"--lr", type=float, default=None
"--pretrained", action="store_true"
"--blur", action="store_true"
"--blur-kernel", type=int, default=5
"--blur-sigma", type=float, default=2.0
"--samples-per-class", type=int, default=2
"--seed", type=int, default=42
```

## Using Custom Image Folder

Some datasets are PyTorch native; using `custom_folder.py` we can create our own dataset from disk to load into our experiments. Class names and integer labels are inferred directly from folder structure.

### Organize Images on Disk

Use this folder structure exactly for inference to work:

```text
CV_project/
└── data/
    └── aircraft_vs_ships/
        ├── train/
        │   ├── airplane/          # Assigned label 0
        │   │   ├── img_001.jpg
        │   │   └── img_002.png
        │   └── ship/              # Assigned label 1
        │       ├── boat_01.jpg
        │       └── boat_02.jpeg
        └── test/
            ├── airplane/
            │   └── test_01.jpg
            └── ship/
                └── test_02.jpg
```

### Usage Examples

```bash
# 1. Train & evaluate ResNet-18 on clean images
python run_experiment.py \
  --model resnet18 \
  --dataset custom_folder \
  --data-root ./data/aircraft_vs_ships \
  --epochs 20

# 2. Evaluate DeiT-Tiny on the same dataset
python run_experiment.py \
  --model deit_tiny \
  --dataset custom_folder \
  --data-root ./data/aircraft_vs_ships \
  --epochs 20

# 3. Run with Gaussian blur corruption applied to the test set
python run_experiment.py \
  --model deit_tiny \
  --dataset custom_folder \
  --data-root ./data/aircraft_vs_ships \
  --epochs 20 \
  --blur \
  --blur-kernel 5 \
  --blur-sigma 2.0
```