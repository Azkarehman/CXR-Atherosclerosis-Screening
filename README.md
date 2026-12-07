<div align="center">

# Opportunistic Screening of Carotid Atherosclerosis and Cardiovascular Mortality Risk Using Chest Radiographs

### A Comparative Study of Foundation Models

[![Journal](https://img.shields.io/badge/Published%20in-Journal%20of%20the%20American%20Heart%20Association-C8102E?style=for-the-badge)](https://www.ahajournals.org/doi/10.1161/JAHA.125.048485)
[![Paper](https://img.shields.io/badge/Paper-DOI%3A10.1161%2FJAHA.125.048485-0072B2?style=for-the-badge)](https://doi.org/10.1161/JAHA.125.048485)
[![Year](https://img.shields.io/badge/2026-15(17)%3Ae048485-555555?style=for-the-badge)](#-citation)

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![LoRA](https://img.shields.io/badge/Fine--tuning-LoRA-8A2BE2?style=flat-square)
![Survival](https://img.shields.io/badge/Survival%20analysis-lifelines-2E8B57?style=flat-square)

**Azka Rehman**\*, **Jaewon Kim**\*, Hyeokjong Lee, Jooyoung Chang, Sang Min Park

Department of Biomedical Sciences, Seoul National University Graduate School, Seoul, Republic of Korea

<sub>\* These authors contributed equally to this work.</sub>

</div>

---

## 🩺 Overview

Chest X-rays are among the most common imaging exams performed, yet they are rarely used to assess cardiovascular risk. This repository contains the official code for **opportunistic screening of carotid atherosclerosis from routine chest radiographs** using foundation models.

We benchmark **four foundation models** (Rad-DINO, DINOv2, OpenCLIP, CheXagent) under **three fine-tuning strategies** (linear probing, selective fine-tuning, LoRA), and derive a **Deep-Learning Chest X-ray Atherosclerosis Score (DL_CXAS)**. We then validate DL_CXAS against long-term **cardiovascular mortality** and check whether model explanations focus on clinically relevant anatomy.

<p align="center">
  <img src="assets/workflow.png" alt="Overall workflow for deriving DL_CXAS" width="100%">
</p>
<p align="center"><sub><b>Overall workflow.</b> (1) Fine-tune foundation models on labeled chest X-rays, (2) assess explainability with Grad-CAM and the Clinical Relevance Index, (3) select the clinically relevant model (Rad-DINO + LoRA), and (4) validate DL_CXAS against CVD mortality. Figure from <a href="https://doi.org/10.1161/JAHA.125.048485">Rehman et al., JAHA 2026</a> (CC BY-NC-ND 4.0).</sub></p>

---

## ✨ Key Findings

| | Result |
|---|---|
| 🏆 **Best discrimination** | Rad-DINO + selective fine-tuning: **AUC 0.740** (95% CI 0.709–0.769) |
| 🔍 **Best explainability** | Rad-DINO + LoRA: highest Clinical Relevance Index (**CRI 0.3145**) with competitive AUC 0.735 |
| ❤️ **Mortality risk** | DL_CXAS independently associated with CVD mortality: **adjusted HR 9.36** (95% CI 3.35–26.15, high vs. low risk); **c-index 0.73** |

---

## 🧠 Foundation Models

| Model | Backbone | Pretraining | Paper |
|---|---|---|---|
| **Rad-DINO** | ViT-B/14 | Self-supervised on chest X-rays | [arXiv:2401.10815](https://arxiv.org/abs/2401.10815) |
| **DINOv2** | ViT-g/14 | Self-supervised on LVD-142M | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) |
| **OpenCLIP** | ViT-G/14 | Contrastive image–text on LAION-5B | [arXiv:2212.07143](https://arxiv.org/abs/2212.07143) |
| **CheXagent** | Vision encoder + LLM | Chest X-ray image–text datasets | [arXiv:2401.12208](https://arxiv.org/abs/2401.12208) |

### Fine-tuning strategies

- **Linear probing** — frozen encoder + trainable linear classifier
- **Selective fine-tuning** — unfreeze the last transformer block + classifier
- **LoRA** — low-rank adapters in the attention layers + classifier

### DL_CXAS

The score is the sigmoid output of the classification head on top of the encoder:

$$\text{DL\_CXAS} = \sigma\big(g_\phi(f_\theta(x))\big)$$

Scores are split into **low / medium / high risk** by tertiles and evaluated with **Cox proportional hazards models** for cardiovascular mortality.

---

## 📁 Repository Structure

```
├── src/
│   ├── data/
│   │   ├── dataset.py                    # PyTorch dataset for chest X-ray loading
│   │   ├── dataset_auxiliary.py          # Dataset with auxiliary outputs (age, sex)
│   │   ├── mixup.py                      # Mixup augmentation
│   │   └── mixup_auxiliary.py            # Mixup for multi-task learning
│   ├── models/
│   │   ├── foundation_models.py          # Rad-DINO, DINOv2, OpenCLIP, CheXagent
│   │   └── foundation_models_auxiliary.py# Multi-task model variants
│   ├── training/
│   │   ├── train_lora.py                 # Main training script (LoRA / probing / selective FT)
│   │   ├── train_lora_auxiliary.py       # Multi-task training
│   │   ├── test.py                       # Model evaluation
│   │   └── run.sh                        # Training shell script
│   ├── inference/
│   │   ├── inference.py                  # Predictions on test data
│   │   ├── inference_auxiliary.py        # Multi-task inference
│   │   ├── accuracy.py                   # AUC and accuracy
│   │   ├── auc_inference.py              # AUC + threshold optimization
│   │   ├── all_metrics.py                # AUC, sensitivity, specificity, etc.
│   │   ├── save_gradcam.py               # Grad-CAM generation
│   │   └── run.sh                        # Inference shell script
│   ├── explainability/
│   │   ├── save_gradcam.py               # Grad-CAM heatmaps
│   │   ├── save_gradcam_auxiliary.py     # Grad-CAM for multi-task models
│   │   ├── auc_threshold.py              # AUC and threshold analysis
│   │   ├── gradcam.sh                    # Batch Grad-CAM processing
│   │   └── segmentation_comparison/
│   │       ├── segment.py                # Anatomical segmentation
│   │       ├── gradcam_iou.py            # Clinical Relevance Index (CRI)
│   │       └── segment.sh
│   ├── survival_analysis/
│   │   └── framingham_risk_score.py      # Framingham Risk Score
│   └── utils/
│       └── create_table2.py              # Cohort characteristics table
├── notebooks/
│   ├── data_preparation.ipynb
│   ├── model_evaluation.ipynb
│   ├── statistical_tests.ipynb
│   ├── survival_analysis.ipynb           # Cox regression
│   ├── survival_analysis_all_models.ipynb
│   ├── tables_for_paper.ipynb
│   └── segmentation_visualization.ipynb
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Azkarehman/CXR-Atherosclerosis-Screening.git
cd CXR-Atherosclerosis-Screening

pip install torch torchvision timm transformers lifelines scikit-learn \
            wandb pydicom opencv-python matplotlib
```

**Requirements:** Python 3.8+, PyTorch, torchvision, timm, Hugging Face Transformers, lifelines, scikit-learn, wandb, pydicom, OpenCV, matplotlib.

---

## 🚀 Usage

**Training** (LoRA fine-tuning with Rad-DINO)

```bash
python src/training/train_lora.py \
    --model rad_dino \
    --train_csv <path_to_train_csv> \
    --val_csv <path_to_val_csv> \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4
```

**Inference**

```bash
python src/inference/inference.py \
    --model rad_dino \
    --checkpoint <path_to_checkpoint> \
    --test_csv <path_to_test_csv>
```

**Explainability** (Grad-CAM)

```bash
python src/explainability/save_gradcam.py \
    --model rad_dino \
    --checkpoint <path_to_checkpoint>
```

**Survival analysis** — see `notebooks/survival_analysis.ipynb` for the Cox regression workflow.

---

## 🔒 Data Availability

The dataset was collected at the **Health Promotion Center of Seoul National University Hospital (HPC-SNUH)**. Because of patient privacy regulations, the data cannot be shared publicly. Access may be requested from the corresponding authors with appropriate IRB approval.

## ⚖️ Ethics

This study was approved by the Institutional Review Board of Seoul National University Hospital (IRB No. **H-1703-044-837**) with a waiver of informed consent. All data were anonymized.

---

## 📖 Citation

If you find this work useful, please cite:

> Rehman A\*, Kim J\*, Lee H, Chang J, Park SM. Opportunistic Screening of Carotid Atherosclerosis and Cardiovascular Mortality Risk Using Chest Radiographs: A Comparative Study of Foundation Models. *Journal of the American Heart Association*. 2026;15(17):e048485. [doi:10.1161/JAHA.125.048485](https://doi.org/10.1161/JAHA.125.048485)

```bibtex
@article{rehman2026atherosclerosis,
  title   = {Opportunistic Screening of Carotid Atherosclerosis and Cardiovascular Mortality Risk Using Chest Radiographs: A Comparative Study of Foundation Models},
  author  = {Rehman, Azka and Kim, Jaewon and Lee, Hyeokjong and Chang, Jooyoung and Park, Sang Min},
  journal = {Journal of the American Heart Association},
  volume  = {15},
  number  = {17},
  pages   = {e048485},
  year    = {2026},
  doi     = {10.1161/JAHA.125.048485}
}
```

---

## 📬 Contact

- **Azka Rehman** — [GitHub @Azkarehman](https://github.com/Azkarehman)
- **Sang Min Park, MD, MPH, PhD** (corresponding author) — smpark.snuh@gmail.com
- **Jooyoung Chang** — joomyjoo@gmail.com

<div align="center">
<sub>⭐ If this repository helps your research, please consider giving it a star!</sub>
</div>
