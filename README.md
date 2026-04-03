# FaceForensics++ (C23) Forgery Localization - SVM + U-Net + DeepLabv3+
---
This project is a project for:
1) **Detecting** manipulated frames (real vs fake), and  
2) **Localizing** manipulated regions at the pixel level (forgery masks)  
on **FaceForensics++ (C23 compression)**.

---

## What’s in this repo

### Notebooks
- **`models.ipynb`**
  - Frame-level detection (SVM baseline)
  - Pixel-level localization using **U-Net** and **DeepLabv3+**
  - Standard segmentation evaluation + qualitative visualizations

- **`GAN_model.ipynb`**
  - A **GAN-based forgery segmentation** setup:
    - **Generator** predicts a 2-channel forgery mask (logits → probabilities)
    - **Discriminator** judges whether a mask is “real” (pseudo/GT) vs “generated”, conditioned on the input image
  - Includes **pseudo-mask generation** (difference-based + alignment) to train on a manageable subset

---

## Dataset

### FaceForensics++ (C23)
You need FaceForensics++ with **C23** compression available locally, or mounted in your runtime.

### In `GAN_model.ipynb` (Kaggle-style pathing)
The notebook is written to work with a Kaggle dataset layout, e.g.
- `ROOT = "/kaggle/input/ff-c23/FaceForensics++_C23"`
- `METHOD = "Deepfakes"` (can be swapped to other manipulation types if your folder exists)

If you run on **Colab**, just change `ROOT` to your Drive path and remove/skip the `kagglehub` download cell.

---

## Project structure (recommended)

```

.
├── models.ipynb
├── GAN_model.ipynb
└── Readne.md

```

---

## Quickstart

### Option A: Run baseline models (`models.ipynb`)
1. Set `DATA_ROOT` to your FF++ C23 directory
2. Run all cells top-to-bottom
3. You’ll get:
   - SVM real/fake results
   - U-Net + DeepLabv3+ masks and metrics
   - Visual comparisons and error cases

### Option B: Run GAN segmentation (`GAN_model.ipynb`)
1. Set dataset root and method:
   - `ROOT = ...`
   - `METHOD = "Deepfakes"`
2. Run extraction to build a **subset**:
   - Saves images + masks into an output cache folder (default like `/kaggle/working/ffpp_subset_aligned/...`)
3. Train the GAN segmentation model
4. Evaluate:
   - Frame-level AUC using a “99th percentile fake evidence” score
   - Fake-only IoU (and threshold sweeps)
   - Pixel metrics (Pixel Acc / Dice / Precision / Recall / IoU)

---

## What this models.ipynb does

### 1) Frame-level detection (coarse)
Trains/evaluates a **traditional classifier (SVM)** to predict whether a frame is real or fake.

### 2) Pixel-level localization (fine)
Trains/evaluates **segmentation models** to predict a binary forgery mask:
- **U-Net**
- **DeepLabv3+**

### 3) Evaluation + visual evidence
Computes segmentation metrics (recommended):
- **Pixel Accuracy**
- **Dice Score**
- **Precision / Recall**
- **IoU (Jaccard)**

Generates qualitative visualizations (overlays / error cases) so results are interpretable.


## GAN_model.ipynb details (what it’s doing)

### 1) Pseudo-mask generation (weak supervision)
Since GT masks may not be present/used, the notebook builds **pseudo masks** by:
- Taking **absolute difference** between a fake frame and an **aligned** original frame
- Smoothing (Gaussian blur)
- **Adaptive thresholding** (e.g., 95th percentile)
- Morphological cleanup (open/close + dilation)

It also attempts **frame alignment** by searching a small window around a frame index and selecting the closest original frame to reduce misalignment noise.

Images/masks are resized to **256×192** to match the paper-style resolution and keep training lightweight.

### 2) Generator (G)
A U-Net-like encoder/decoder that outputs **2-channel logits** (real vs fake mask):
- Downsamples input (256×192×3) → (8×6)
- High-capacity bottleneck (includes a 4096-channel block)
- Upsamples back to full resolution with skip-style concatenations

### 3) Discriminator (D)
A small CNN that takes **(image || mask)** concatenated along channels:
- Input channels: **3 + 2 = 5**
- Outputs a single logit: “real mask” vs “generated mask”

### 4) Losses + training schedule
- **Label loss:** `BCEWithLogitsLoss(G_logits, pseudo_mask_onehot)`
- **Adversarial loss:** D tries to classify (image||mask) as real vs fake, and G tries to fool D
- Training uses:
  - **Warmup epoch**: train G with label loss only (stability)
  - Then alternate D-step and G-step
  - Gradient clipping for stability, small `W_ADV` relative to label loss

