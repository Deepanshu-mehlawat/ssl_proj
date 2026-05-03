# Self-Supervised Learning for Tuberculosis Detection

### Cross-Dataset Generalization Study

---

## Overview

This project explores the effectiveness of self-supervised learning (SSL) methods for detecting tuberculosis (TB) from chest X-ray images, with a focus on evaluating cross-domain generalization — how well models trained on one dataset perform on a completely different one.

**Core Objective:** Train on the **Shenzhen dataset** → Evaluate blindly on the **Montgomery dataset**

---

## Models Compared

| Model  | Type                  | Backbone           | Pretrained        |
| ------ | --------------------- | ------------------ | ----------------- |
| SimCLR | Contrastive SSL       | ResNet             | No (from scratch) |
| MoCo   | Contrastive SSL       | ResNet             | Yes (ImageNet)    |
| DINOv2 | Self-Distillation SSL | Vision Transformer | Yes               |

---

## Datasets

### Shenzhen Dataset _(Training)_

- Chest X-rays with patient metadata
- Fields: `study_id`, `sex`, `age`, `findings`

### Montgomery Dataset _(Blind Test)_

- Chest X-rays with slightly different metadata schema
- Fields: `study_id`, `gender`, `age`, `findings`

**Classification Task:** Binary

- `0` → Normal
- `1` → Tuberculosis

---

## Environment Setup

### 1. Create Conda Environment

```bash
conda create -n ssl_tb python=3.10 -y
conda activate ssl_tb
```

### 2. Install PyTorch (CUDA 11.8)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Verify GPU availability:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

### 3. Install Dependencies

```bash
pip install pandas scikit-learn matplotlib seaborn tqdm \
            opencv-python albumentations timm lightly joblib
```

---

## Project Structure

```
tuberColosis/
│
├── dataset.py               # Dataset loaders and transforms
├── utils.py                 # Shared utilities
├── train_ssl.py             # SimCLR self-supervised training
├── train_all_models.py      # Feature extraction + classifier training
├── test_all_models.py       # Cross-dataset evaluation
│
├── simclr_backbone.pth      # Saved SimCLR backbone
│
└── outputs/
    ├── simclr/              # SimCLR artifacts
    ├── moco/                # MoCo artifacts
    └── dino/                # DINOv2 artifacts
```

---

## Pipeline

### Step 1 — Self-Supervised Pretraining (SimCLR)

```bash
python train_ssl.py
```

- Trains SimCLR on Shenzhen images (no labels used)
- Saves the learned backbone to `simclr_backbone.pth`

---

### Step 2 — Classifier Training (All Models)

```bash
python train_all_models.py
```

For each model, this step:

1. Loads the respective backbone (SimCLR / MoCo / DINOv2)
2. Extracts image feature embeddings
3. Appends normalized metadata features (age + gender)
4. Trains a Logistic Regression classifier
5. Saves the classifier and feature scaler

---

### Step 3 — Cross-Dataset Evaluation (Montgomery)

```bash
python test_all_models.py
```

Evaluates all trained classifiers on the unseen Montgomery dataset and saves:

- `metrics.json` — quantitative scores
- `confusion_matrix.png` — per-class prediction breakdown

---

## Feature Engineering

Each sample is encoded as a concatenation of image and metadata features:

```
Final Feature Vector = [Image Embeddings] + [Age (normalized)] + [Gender (binary)]
```

**Metadata handling:**

- `sex` / `gender` fields unified → binary encoded (`M=1`, `F=0`)
- Age normalized as `age / 100`
- Schema differences between datasets handled with safe field access

---

## Evaluation Metrics

Each model is assessed on:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

---

## Results — Montgomery Dataset (Cross-Domain)

### 🥇 DINOv2 — Best Performance

| Metric   | Score |
| -------- | ----- |
| Accuracy | 66.6% |
| ROC-AUC  | 0.80  |

> High recall for TB cases (clinically critical), balanced across classes, best overall generalization.

---

### 🥈 MoCo — Baseline

| Metric   | Score |
| -------- | ----- |
| Accuracy | 62.3% |
| ROC-AUC  | 0.68  |

> Biased toward predicting "Normal"; low TB detection recall.

---

### ❌ SimCLR — Underperformed

| Metric   | Score |
| -------- | ----- |
| Accuracy | 42.7% |
| ROC-AUC  | 0.48  |

> Feature collapse observed. Attributed to small dataset size and insufficient augmentation diversity.

---

## Key Insights

**1. Transformer SSL > CNN SSL**
DINOv2 significantly outperformed both contrastive CNN methods under cross-domain conditions.

**2. Domain Shift is Real**
A meaningful performance drop occurs when moving from Shenzhen → Montgomery, confirming the challenge of domain generalization in medical imaging.

**3. Metadata Helps — But Only When Consistent**
Incorporating patient metadata improves performance, but mismatched schema between datasets can introduce noise if not handled carefully.

**4. SimCLR Requires Scale**
Contrastive methods like SimCLR underperform in low-data regimes; they depend on large batches and strong augmentation strategies.

---

## Limitations

- Small dataset sizes constrain SSL effectiveness
- SimCLR not fully tuned (augmentation pipeline, projection head)
- MoCo used only as a pretrained baseline (no custom momentum encoder/queue)
- No domain adaptation techniques applied

---

## Future Work

- [ ] Full MoCo implementation with momentum encoder and memory queue
- [ ] Stronger SimCLR augmentations (multi-crop, blur, solarization)
- [ ] Domain adaptation (adversarial alignment, DANN)
- [ ] Grad-CAM visual explanations for interpretability
- [ ] Fine-tuning (vs. linear probing) experiments
- [ ] Larger external TB datasets (NIH ChestX-ray14, TBX11K)

---

## Research Direction

This project empirically demonstrates that self-supervised models exhibit meaningfully different behavior under domain shift in medical imaging contexts.

**Potential paper title:**

> _"Evaluating Self-Supervised Learning Methods for Cross-Domain Tuberculosis Detection in Chest X-rays"_

---

## Conclusion

| Model  | AUC  | Cross-Domain Robustness |
| ------ | ---- | ----------------------- |
| DINOv2 | 0.80 | ✅ Best                 |
| MoCo   | 0.68 | ⚠️ Moderate             |
| SimCLR | 0.48 | ❌ Collapsed            |

DINOv2's pretrained Vision Transformer representations generalize most effectively across datasets, making it the strongest candidate for real-world TB screening pipelines. Cross-dataset evaluation should be treated as a mandatory benchmark in any medical imaging research involving SSL.

---

_Pipeline is modular and research-ready — new SSL methods, datasets, and classifiers can be plugged in with minimal modification._
