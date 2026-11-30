<div align="center">

# 🧠 CVRIE - Machine Learning for Medical Data

**Brain tumor detection from MRI scans & unsupervised clustering of patient testimonies**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Accuracy](https://img.shields.io/badge/SVC%20accuracy-94.7%25-success)

<img src="assets/mri_samples.png" width="720" alt="Sample MRI scans for each class">

</div>

---

## 📌 Overview

This project explores two classic machine learning problems on medical data:

| | Task | Data | Approach | Result |
|---|---|---|---|---|
| **1** | **Supervised**: classify brain MRI scans into 4 classes | ~7,000 MRI images (Kaggle) | Grayscale 128×128 → PCA (95% variance) → SVC / Random Forest | **94.7% accuracy** (SVC) |
| **2** | **Unsupervised**: group patient testimonies by symptom type | 1,011 free-text testimonies | Text cleaning → TF-IDF → PCA → KMeans | **10 interpretable clusters** |

---

## 1️⃣ Brain Tumor Classification (Supervised)

**Goal:** detect whether a brain MRI shows a **glioma**, a **meningioma**, a **pituitary tumor**, or a **healthy** brain.

### Data cleaning

The raw dataset had three issues, each detected during a pre-analysis and fixed:

- **Heterogeneous resolutions** (from 150 px to 2,000 px wide) → all images resized to **128 × 128**
- **RGB encoding** of grayscale scans → converted to a **single channel**
- **Class imbalance** (1,621 to 2,000 images per class) → **random downsampling** to 1,621 per class (6,484 images total)

<p align="center">
  <img src="assets/balancing.png" width="820" alt="Class distribution before and after balancing">
</p>

### Feature space

Each image is flattened into a 16,384-pixel vector, standardized, then reduced with **PCA** (95% of variance kept). Even in 2D, the classes already form distinct regions:

<p align="center">
  <img src="assets/pca_mri.png" width="560" alt="PCA 2D projection of the MRI classes">
</p>

### Models & results

Both models were tuned with **GridSearchCV** (5-fold cross-validation) and evaluated on a held-out 20% test set (1,297 images).

| Model | Best hyperparameters | Test accuracy |
|---|---|---|
| **SVC (RBF kernel)** | `C=100`, `gamma=1e-4` | **94.7%** |
| Random Forest | tuned `n_estimators`, `max_depth`, `min_samples_split` | 88.4% |

<p align="center">
  <img src="assets/confusion_matrices.png" width="860" alt="Confusion matrices of SVC and Random Forest">
</p>

The SVC recognizes healthy brains and pituitary tumors almost perfectly (98% recall). Most remaining errors are between **glioma and meningioma**, two tumor types that also look similar to the human eye.

<p align="center">
  <img src="assets/prediction.png" width="300" alt="Example prediction on an MRI scan">
  <br><em>End-to-end pipeline on a single scan → predicted <b>meningioma</b></em>
</p>

---

## 2️⃣ Patient Testimony Clustering (Unsupervised)

**Goal:** automatically group 1,011 patient testimonies (e.g. *"A short sprint brought on a twinge in the back of my thigh…"*) by the kind of symptom they describe, without any labels.

### Data cleaning

The pre-analysis found **397 rows** where the testimony had been written in the wrong column. Missing values and malformed entries matched row-for-row, so the columns were **swapped back** to recover every testimony without dropping a single row.

<p align="center">
  <img src="assets/column_fix.png" width="760" alt="Missing values before and after the column fix">
</p>

### Pipeline

1. **Text normalization**: lowercase, punctuation and non-ASCII removal
2. **TF-IDF** vectorization with unigrams, bigrams and English stop-word filtering → 3,047 features
3. **PCA** keeping 90% of the variance → 620 dimensions
4. **Choosing k** with the elbow and silhouette methods → **k = 10**
5. **KMeans vs. Agglomerative clustering** → KMeans selected for its higher silhouette score

<p align="center">
  <img src="assets/elbow_silhouette.png" width="860" alt="Elbow and silhouette methods">
</p>

### Discovered clusters

<p align="center">
  <img src="assets/kmeans_clusters.png" width="620" alt="KMeans clusters in PCA space">
</p>

The clusters map to clear medical themes, found purely from the text:

| Cluster | Theme | Top terms |
|---|---|---|
| 0 | Arm & wrist | elbow, palm, forearm, wrist |
| 1 | Knee & leg | knee, ache, leg, thigh, hip |
| 2 | Skin rashes | rash, itchy, spots, hives |
| 3 | Headaches | throbbing pain, head, vision, nauseated |
| 4 | Respiratory | cough, chest, breathing, tightness |
| 5 | Shoulder | shoulder, reaching, sharp, tender |
| 6 | Cold / ENT | runny nose, throat, congestion |
| 7 | General / blood pressure | blood pressure, doctor, pale |
| 8 | Burns | hot, skin, blister, red |
| 9 | Ear | ear pain, fever, hear |

> ⚠️ Silhouette scores stay low (≈ 0.015), which is typical for short, overlapping medical texts in a high-dimensional TF-IDF space. The clusters are best read through their themes rather than as sharply separated groups.

---

## 🗂️ Repository Structure

```
.
├── install_dataset.ipynb   # Dataset choice & download (Kaggle)
├── supervised.ipynb        # MRI cleaning, PCA, SVC vs Random Forest
├── unsupervised.ipynb      # Testimony cleaning, TF-IDF, KMeans clustering
├── Student_Dataset.csv     # Patient testimonies (unsupervised part)
└── assets/                 # Figures used in this README
```

## 🚀 Getting Started

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn pillow kagglehub jupyter
jupyter notebook
```

Run `install_dataset.ipynb` first to download the MRI dataset ([Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/miadul/brain-tumor-mri-dataset)) into `datasets/`, then open `supervised.ipynb` or `unsupervised.ipynb`.

---

<div align="center">
<sub>Team project made at <b>Epitech</b> (2026).</sub>
</div>
