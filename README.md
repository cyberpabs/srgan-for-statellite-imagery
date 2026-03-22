# SRGAN for Satellite Image Super-Resolution

Training a Super-Resolution Generative Adversarial Network (SRGAN) to enhance low-resolution Sentinel-2 satellite imagery using high-resolution SPOT6 imagery as ground truth, based on the [WorldStrat dataset](https://zenodo.org/records/6810792).

---

## Overview

| | |
|---|---|
| **Task** | Cross-sensor satellite image super-resolution (4x) |
| **Input** | Sentinel-2 L2A multispectral imagery (~160px, 10m/px) |
| **Target** | SPOT6 multispectral imagery (~640px, 1.5m/px) |
| **Dataset** | WorldStrat (Zenodo 6810792) — 1,696 matched LR/HR pairs |
| **Hardware** | RTX 2070 Super, PyTorch cuda backend |
| **Framework** | PyTorch 2.x, rasterio, scikit-image |

---

## Results

Evaluated on 170 test samples after full training.

| Metric | Score | Std Dev |
|---|---|---|
| PSNR | 16.72 dB | ±3.18 dB |
| SSIM | 0.5204 | ±0.1413 |
| Samples evaluated | 170 | — |
| Best case | 24.28 dB | sample 270 |
| Worst case | 8.88 dB | sample 1090 |

![PSNR and SSIM distributions](eval_distributions.png)

### Best vs Worst Result

![Best and worst SRGAN results](visual_comparison.png)

The best case (top row, PSNR 24.28 dB) is an arid terrain scene with strong temporal alignment between Sentinel-2 and SPOT6. The worst case (bottom row, PSNR 8.88 dB) is an urban scene where the LR input shows winter snow cover while the HR ground truth shows the same location in summer — a fundamental limitation of cross-temporal pairing.

---

## Dataset

The WorldStrat dataset must be downloaded from Zenodo (total ~38.1 GB). Only the following files are needed for training:

| File | Size | Purpose |
|---|---|---|
| `hr_dataset_raw.tar.gz` | 11.3 GB | SPOT6 high-resolution targets |
| `lr_dataset_l2a.tar.gz` | 26.8 GB | Sentinel-2 low-resolution inputs |
| `metadata.csv` | 14.6 MB | LR/HR location pairing |
| `stratified_train_val_test_split.csv` | 282 KB | Official train/val/test split |

**Download using zenodo-get:**

```python
from zenodo_get import download

download(
    record_or_doi="6810792",
    output_dir="./data",
    file_glob=[
        "hr_dataset_raw.tar.gz",
        "lr_dataset_l2a.tar.gz",
        "metadata.csv",
        "stratified_train_val_test_split.csv"
    ],
)
```

**Extract:**

```python
import os
os.makedirs("./worldstrat/hr", exist_ok=True)
os.makedirs("./worldstrat/lr", exist_ok=True)
```

```bash
tar -xzf data/hr_dataset_raw.tar.gz -C ./worldstrat/hr/
tar -xzf data/lr_dataset_l2a.tar.gz -C ./worldstrat/lr/
```

**Verify extraction:**

```bash
tar -tzf ./data/hr_dataset_raw.tar.gz | head -20
```

### Band Structure

**LR — Sentinel-2 L2A** (`*-N-L2A_data.tiff`, float32, 12 bands, ~161x156px)

![Sentinel-2 all 12 bands](lr_bands.png)

Bands used for RGB: `[4, 3, 2]` = Red, Green, Blue. Band 1 (coastal aerosol) and Band 10 (cirrus) are at 60m resolution and discarded.

**HR — SPOT6 Multispectral** (`IMG_SPOT6_MS_*.JP2`, uint16, 4 bands, ~792x792px)

![SPOT6 all 4 bands](hr_bands.png)

Bands used for RGB: `[1, 2, 3]` = Red, Green, Blue. Band 4 is NIR.

### Sample LR/HR Pairs

After correct band selection, LR and HR images show consistent natural colours across diverse land cover types:

![Sample LR/HR matched pairs](multi_pairs.png)

A single matched pair (same location, Sentinel-2 input vs SPOT6 target):

![Single LR/HR pair](sample_pair.png)

---

## Architecture

### Generator
- Initial 9x9 conv + PReLU
- 16 Residual Blocks (3x3 conv, BatchNorm, PReLU)
- 2x PixelShuffle upsampling blocks (4x total)
- Final 9x9 conv + tanh

### Discriminator
- VGG-style with 8 conv blocks (64 to 512 channels)
- Strided convolutions for downsampling
- Two FC layers + sigmoid

### Loss Function

```
L = MSE(SR, HR) + 0.006 * VGG(SR, HR) + 0.001 * BCE(D(SR), 1)
```

- **Pixel loss (MSE)**: reconstruction fidelity
- **Perceptual loss**: VGG19 feature matching (relu5_4)
- **Adversarial loss**: GAN training signal

---

## Training

Training uses random 128x128 HR patches (32x32 LR patches) for efficiency. Full-image training at 640x640 was ~120 min/epoch; patch-based training is ~8 min/epoch on M4.

**Phase 1 — Pixel warmup (epochs 1-10):** Generator trained with MSE only for stable initialisation.

**Phase 2 — Full SRGAN (epochs 11-50):** All three loss components active.

Checkpoints are saved every epoch, enabling resume after interruption:

```python
# Resume automatically if checkpoint exists
if os.path.exists("checkpoint_latest.pt"):
    ck = torch.load("checkpoint_latest.pt", map_location=device)
    G.load_state_dict(ck["G"])
    START_EPOCH = ck["epoch"] + 1
```

| Parameter | Value |
|---|---|
| Batch size | 16 patches |
| Learning rate | 1e-4 (Adam) |
| HR patch size | 128 x 128 px |
| LR patch size | 32 x 32 px |
| Scale factor | 4x |
| Residual blocks | 16 |
| Epochs completed | 50 / 50 |

A system reboot mid-training required checkpoint resume. Checkpoints are saved every epoch so training continues from where it left off with no data loss.

---

## Key Challenges

**Cross-sensor domain gap.** Sentinel-2 and SPOT6 have different spectral responses, contrast profiles, and atmospheric correction pipelines. The model must learn spatial upscaling and implicit sensor transfer simultaneously.

**Temporal mismatch.** LR and HR pairs were acquired at different dates, sometimes different seasons. Where snow-covered LR is paired with summer HR, the task is ill-posed regardless of model capacity.

**Compute constraints.** MPS backend does not support fp16 training or multiprocessing DataLoaders stably. Full-image training at 640x640 was ~120 min/epoch, requiring the switch to patch-based training (~8 min/epoch).

---

## Requirements

```bash
pip install -r requirements.txt
```

---

## References

- Ledig et al. (2017). *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network.* CVPR 2017.
- Cornebise et al. (2022). *Open High-Resolution Satellite Imagery: The WorldStrat Dataset.* NeurIPS 2022.
- Wang et al. (2018). *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks.* ECCV 2018 Workshops.
