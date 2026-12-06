# UGV Desert Terrain Semantic Segmentation — Duality Hackathon

An end-to-end **PyTorch** semantic segmentation pipeline built for the **Duality Hackathon** to classify off-road desert terrain into **10 distinct classes** for Unmanned Ground Vehicle (UGV) navigation and obstacle awareness.

Using a **U-Net** architecture with an ImageNet-pretrained **ResNet-34** encoder, the model achieves **78.53% validation micro IoU** over 20 epochs on `512×512` imagery.

---

## Key Highlights

- **10-Class Off-Road Segmentation:** Distinguishes traversable terrain from obstacles (`Trees`, `Bushes`, `Grass`, `Dry Bushes`, `Clutter/Obstacles`, `Flowers`, `Logs`, `Rocks`, `Sand`, and `Sky`).
- **Transfer Learning Backbone:** Built with `segmentation-models-pytorch` (`smp.Unet` + `resnet34` pretrained on ImageNet).
- **Augmentation Pipeline:** Applies `HorizontalFlip` and `ShiftScaleRotate` via `albumentations` to improve generalization across off-road viewpoints.
- **Batch Inference & Visualization:** Generates color-mapped segmentation masks for unseen test images (`inference.py`) and automatically plots training/validation metrics (`generate_report.py`).

---

## Model Performance

Trained for **20 epochs** (`512×512` resolution, batch size `8`, `Adam` optimizer at `LR = 1e-4`, `DiceLoss`).

| Metric | Epoch 1 | Epoch 20 | Change |
| :--- | :---: | :---: | :---: |
| **Validation Micro IoU** | `0.6793` (67.93%) | **`0.7853` (78.53%)** | **+10.60 pp** |
| **Validation Loss** | `0.7881` | **`0.7784`** | -0.0097 |
| **Training Loss** | `0.8378` | **`0.8179`** | -0.0199 |

### Training & Validation Curves

| IoU / Accuracy Curve | Loss Curve |
| :---: | :---: |
| [./final_accuracy_graph.png] | [./final_loss_graph.png] |

---

## Segmentation Classes

Raw mask pixel IDs mapped in `train.py` and class labels defined in `utils.py`:

| Class Index | Raw Mask ID | Label |
| :---: | :---: | :--- |
| 0 | `100` | Trees |
| 1 | `200` | Bushes |
| 2 | `300` | Grass |
| 3 | `500` | Dry Bushes |
| 4 | `550` | Clutter / Obstacles |
| 5 | `600` | Flowers |
| 6 | `700` | Logs |
| 7 | `800` | Rocks |
| 8 | `7100` | Sand |
| 9 | `10000` | Sky |

---

## Repository Structure

```text
UGV_DualityHackthon/
├── train.py                   # U-Net (ResNet-34) training & validation pipeline
├── inference.py               # Batch inference script for test_data/ -> test_predictions/
├── generate_report.py         # Parses training_log.csv and generates metric plots
├── utils.py                   # 10-class RGB color palette and mask colorization helper
├── test.py                    # Initial setup verification script
├── best_model.pth             # Saved PyTorch model checkpoint
├── training_log.csv           # Epoch-by-epoch training/validation loss and IoU logs
├── final_accuracy_graph.png   # Generated IoU progression chart
├── final_loss_graph.png       # Generated loss convergence chart
├── requirements.txt           # Python dependencies
├── config.txt                 # Configuration placeholder
└── Readme.md                  # Project documentation
```

---

## Setup & Installation

```bash
git clone [https://github.com/1yash0804/UGV_DualityHackthon.git](https://github.com/1yash0804/UGV_DualityHackthon.git)
cd UGV_DualityHackthon
pip install -r requirements.txt
```

### Tech Stack
- **Deep Learning:** PyTorch (`>=2.0.0`), Torchvision (`>=0.15.0`), `segmentation-models-pytorch==0.3.3`
- **Computer Vision & Augmentation:** `albumentations==1.3.1`, `opencv-python-headless`
- **Data & Visualization:** `numpy`, `matplotlib`, `tqdm`

---

## Usage

### 1. Training
`train.py` is configured for the Kaggle dataset path (`/kaggle/input/desert-segmentation-data/Dataset_Lite`). Update `DATA_DIR` in `train.py` to point to your local dataset directory, then run:

```bash
python train.py
```

This saves the best checkpoint to `best_model.pth` and logs per-epoch metrics to `training_log.csv`.

### 2. Inference
Place your `.jpg`, `.jpeg`, or `.png` test images inside a `test_data/` directory in the project root, then run:

```bash
python inference.py
```

Colorized segmentation masks are saved automatically to `test_predictions/`.

### 3. Generate Metric Graphs
To regenerate the loss and IoU plots from `training_log.csv`:

```bash
python generate_report.py
```

Outputs `final_accuracy_graph.png` and `final_loss_graph.png` in the root directory.

---

## Future Improvements

- Externalize hyperparameters and dataset paths into `config.txt` or CLI arguments.
- Wire the custom semantic RGB `PALETTE` from `utils.py` into `inference.py` for consistent class-to-color mapping alongside an overlay view.
- Benchmark `DiceLoss(mode='multiclass')` with raw logits against the current configuration and add per-class IoU reporting.
