# LIVENet – Low-Light Image Enhancement

PyTorch re-implementation of **LIVENet** from WACV 2024:

> *LIVENet: A Novel Network for Real-World Low-Light Image Denoising and Enhancement*  
> Makwana et al. – WACV 2024

---

## Architecture Overview

```
Low-light input (Ilow)
        │
  ┌─────▼──────────────────────────────────────────────────┐
  │  Stage 1 – Image Enhancement                           │
  │  ┌──────────────────────┐  ┌───────────────────────┐  │
  │  │ GSIP (Grayscale Pred)│  │ CMIG (Transmission +  │  │
  │  │  6×ResidualSE + LSDB │  │ AtmLight prediction)  │  │
  │  └──────────┬───────────┘  └──────────┬────────────┘  │
  │             │ gray_pred               │ t, atm          │
  │             │              ┌──────────▼────────────┐  │
  │             │              │ ASM: J = (I-A)/t + A  │  │
  │             │              └──────────┬────────────┘  │
  │             │            coarse_rgb   │               │
  │             │   ┌─────────────────────▼────────────┐  │
  │             │   │ YCbCr denoising:                 │  │
  │             │   │   replace Y channel with gray    │  │
  │             │   └─────────────────────┬────────────┘  │
  │             │              denoised_rgb│               │
  └─────────────┼──────────────────────────┼──────────────┘
                │                          │
  ┌─────────────▼──────────────────────────▼──────────────┐
  │  Stage 2 – Refinement                                  │
  │   Encoder-B (gray) ──SFT──► Encoder-A (coarse map)    │
  │                              Decoder → normal-light    │
  └────────────────────────────────────────────────────────┘
```

### Key modules

| Module | Purpose |
|--------|---------|
| `LSDB` | Latent Subspace Denoising Block – learns low-rank feature decomposition |
| `GSIP` | Predicts noise-free grayscale of the normal-light image |
| `CMIG` | Predicts transmission map `t` and atmospheric light `A` |
| `ASM`  | Atmospheric Scattering Model: `J = (I - A)/t + A` |
| `SFTLayer` | Spatial Feature Transform for texture injection in refinement stage |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Dataset (LoLv1)

Download LoLv1 from https://daooshee.github.io/BMVC2018website/ and place as:

```
data/
  ours485/
    low/    ← 485 training low-light images
    high/   ← 485 training normal-light images
  eval15/
    low/    ← 15 test low-light images
    high/   ← 15 test normal-light images
```

---

## Training

```bash
python train.py \
    --train_root data/ours485 \
    --val_root   data/eval15  \
    --epochs     200          \
    --batch_size 4            \
    --patch_size 256          \
    --lr         2e-4
```

## Checkpoints 
best checkpoint path is here- https://drive.google.com/file/d/1gk68k0yTdr-v5yYYRzu9zzFmosa_FtLj/view?usp=sharing
Checkpoints → `checkpoints/`  
TensorBoard logs → `logs/`  
```bash
tensorboard --logdir logs/
```

---

## Evaluation (LoLv1 test set)

```bash
python test.py \
    --mode eval \
    --val_root data/eval15 \
    --ckpt     checkpoints/best.pth \
    --save_dir results/eval15
```

Prints per-image **PSNR / SSIM / MAE / LPIPS** and saves enhanced images.

---

## Single-Image Enhancement (Inference)

```bash
python enhance_image.py \
    --input  my_dark_photo.jpg \
    --ckpt   checkpoints/best.pth \
    --output enhanced.png
```

For large images (limited GPU memory), use tiled inference:

```bash
python enhance_image.py \
    --input     my_dark_photo.jpg \
    --ckpt      checkpoints/best.pth \
    --output    enhanced.png \
    --tile_size 512
```

---

## Batch Inference (folder of dark images)

```bash
python test.py \
    --mode      infer \
    --input_dir dark_images/ \
    --ckpt      checkpoints/best.pth \
    --save_dir  results/infer \
    --save_intermediate   # also saves gray/trans/coarse maps
```

---

## File Structure

```
livenet/
├── model.py          # Full LIVENet architecture (LSDB, GSIP, CMIG, SFT)
├── losses.py         # L1 + SSIM losses for GSIP and refinement stages
├── dataset.py        # LoLv1 dataset loader + single-image inference dataset
├── metrics.py        # PSNR, SSIM, MAE, LPIPS
├── train.py          # Training loop with mixed precision + cosine scheduler
├── test.py           # Evaluation on paired data / inference on unpaired data
├── enhance_image.py  # One-liner quickstart for single image enhancement
└── requirements.txt
```

---

## Citation

```bibtex
@inproceedings{makwana2024livenet,
  title     = {LIVENet: A novel network for real-world low-light image denoising and enhancement},
  author    = {Makwana, Dhruv and Deshmukh, Gayatri and Susladkar, Onkar and Mittal, Sparsh and Teja, R},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  year      = {2024}
}
```
