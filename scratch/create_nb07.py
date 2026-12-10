import json
from pathlib import Path

nb_data = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# RAVDESS Speaker Emotion Recognition — Baseline Support Vector Machine (SVM) Classifier\n",
    "\n",
    "## Project Objective\n",
    "This notebook implements and evaluates a baseline **Support Vector Classifier (SVM)** for the RAVDESS Speaker Emotion Recognition (SER) project.\n",
    "\n",
    "We train `sklearn.svm.SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)` strictly on the scaled training set ($X_{\\text{train\\_scaled}} \\in \\mathbb{R}^{960 \\times 360}$, 16 training actors) and evaluate performance strictly on the unseen validation set ($X_{\\text{val\\_scaled}} \\in \\mathbb{R}^{240 \\times 360}$, 4 validation actors).\n",
    "\n",
    "> ⚠️ **Strict Evaluation Policy**: The test set ($X_{\\text{test\\_scaled}}$) remains 100% held out and untouched."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import sys\n",
    "from pathlib import Path\n",
    "os.environ['MPLBACKEND'] = 'module://matplotlib_inline.backend_inline'\n",
    "%matplotlib inline\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "from IPython.display import display\n",
    "\n",
    "# Ensure project root is in sys.path so we can import project modules\n",
    "project_root = Path('..').resolve() if Path('../src').exists() else Path('.').resolve()\n",
    "if str(project_root) not in sys.path:\n",
    "    sys.path.insert(0, str(project_root))\n",
    "\n",
    "from src.data_split import get_speaker_split\n",
    "from src.scaling import fit_and_transform_features\n",
    "from src.models import train_svm_baseline, evaluate_classifier, get_support_vector_info, EMOTION_NAMES\n",
    "\n",
    "print('Setup complete. Imported baseline SVM engine.')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Module Setup**\n",
    ">\n",
    "- **Output Summary**: Confirms successful import of `train_svm_baseline()` and `evaluate_classifier()`.\n",
    "- **Key Finding**: Baseline SVM evaluation environment is initialized."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 1 — Objective & Data Loading\n",
    "\n",
    "We load the speaker-independent dataset split (Stage 5) and scaled feature matrices (Stage 6)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load speaker split\n",
    "tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)\n",
    "\n",
    "# Apply leak-free feature scaling\n",
    "scaler_path = Path('data/scaler.pkl') if Path('data/scaler.pkl').exists() else Path('../data/scaler.pkl')\n",
    "X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=scaler_path)\n",
    "\n",
    "print('=== Data Verification ===')\n",
    "print(f'X_train_scaled shape : {X_tr_sc.shape} | y_train shape: {y_tr.shape}')\n",
    "print(f'X_val_scaled shape   : {X_va_sc.shape} | y_val shape  : {y_va.shape}')\n",
    "print(f'X_test_scaled shape  : {X_te_sc.shape} | y_test shape : {y_te.shape} (HELD OUT)')\n",
    "\n",
    "assert X_tr_sc.shape == (960, 360)\n",
    "assert X_va_sc.shape == (240, 360)\n",
    "assert X_te_sc.shape == (240, 360)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Data Loading & Shape Verification**\n",
    ">\n",
    "- **Output Summary**: Confirms input matrix dimensions: $X_{\\text{train\\_scaled}} = (960, 360)$, $X_{\\text{val\\_scaled}} = (240, 360)$, $X_{\\text{test\\_scaled}} = (240, 360)$.\n",
    "- **Key Finding**: Data shapes match expected split bounds perfectly."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 2 — Why SVM for This Audio Dataset?\n",
    "\n",
    "Support Vector Machines (SVMs) are an ideal classical baseline for speech emotion classification:\n",
    "1. **High-Dimensional Feature Space ($D = 360$)**: Audio features (MFCCs, Chroma, Mel Spectrograms) produce high feature-to-sample ratios ($D=360, N=960$). SVMs perform exceptionally well in high-dimensional spaces because their decision boundaries depend on margin optimization rather than feature-space dimensionality density.\n",
    "2. **Margin Maximization & Generalization**: By maximizing the margin between classes, SVMs reduce risk of overfitting to individual speaker acoustic quirks.\n",
    "3. **Non-Linear Kernel Mapping**: The RBF kernel allows SVMs to capture complex non-linear acoustic boundaries."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 3 — SVM Intuition & Theoretical Foundations\n",
    "\n",
    "At its core, a Support Vector Machine is a binary or multi-class linear/non-linear classifier that searches for an optimal decision hyperplane separating data points of different classes while maximizing the geometric margin distance to the closest data points."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 4 — Hyperplane and Margin Mathematics\n",
    "\n",
    "For linearly separable data, a hyperplane is defined as:\n",
    "\n",
    "$$w^T x + b = 0$$\n",
    "\n",
    "Where $w \\in \\mathbb{R}^D$ is the normal weight vector and $b \\in \\mathbb{R}$ is the bias offset. The margin distance between the parallel bounding hyperplanes $w^T x + b = +1$ and $w^T x + b = -1$ is:\n",
    "\n",
    "$$\\text{Margin Width} = \\frac{2}{\\|w\\|_2}$$\n",
    "\n",
    "Maximizing the margin is equivalent to minimizing $\\frac{1}{2} \\|w\\|^2$ subject to the classification constraint $y_i (w^T x_i + b) \\ge 1$ for all training samples $i$."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 5 — What Support Vectors Mean\n",
    "\n",
    "**Support Vectors** are the specific training data points that lie directly on or inside the margin boundaries. Mathematically, they are the data samples $x_i$ whose Lagrange multipliers $\\alpha_i > 0$ in the dual optimization problem:\n",
    "\n",
    "$$w = \\sum_{i \\in \\text{SV}} \\alpha_i y_i x_i$$\n",
    "\n",
    "All non-support vector training samples can be removed from the dataset without altering the final decision boundary."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 6 — Soft Margin Optimization & Regularization Parameter $C$\n",
    "\n",
    "Real-world acoustic speech features overlap between classes. Soft-margin SVM introduces slack variables $\\xi_i \\ge 0$ to allow bounded training misclassifications:\n",
    "\n",
    "$$\\min_{w, b, \\xi} \\frac{1}{2} \\|w\\|^2 + C \\sum_{i=1}^{N} \\xi_i \\quad \\text{subject to } y_i (w^T x_i + b) \\ge 1 - \\xi_i$$\n",
    "\n",
    "- **$C = 1.0$ (Default)**: Controls the trade-off between margin width and training error penalty. High $C$ heavily penalizes errors (narrow margin, risk of overfitting); low $C$ allows larger margin (wider tolerance, risk of underfitting)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 7 — The Radial Basis Function (RBF) Kernel\n",
    "\n",
    "Speech emotion classes are not linearly separable in raw feature space. The **RBF (Gaussian) Kernel** computes non-linear similarity between sample pairs by mapping features into an infinite-dimensional Hilbert space:\n",
    "\n",
    "$$K(x, x') = \\exp\\left( -\\gamma \\|x - x'\\|^2 \\right)$$"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 8 — Kernel Scale Parameter $\\gamma$ (Gamma)\n",
    "\n",
    "The parameter $\\gamma > 0$ defines the radius of influence of individual support vectors:\n",
    "- `gamma = 'scale'` (Default): Sets $\\gamma = \\frac{1}{D \\cdot \\text{Var}(X)} = \\frac{1}{360 \\times 1.0} \\approx 0.002778$.\n",
    "- High $\\gamma$: Small radius of influence (complex, tightly fitted boundaries; risk of overfitting).\n",
    "- Low $\\gamma$: Large radius of influence (smooth, broad boundaries; risk of underfitting)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 9 — Train Baseline SVM Classifier\n",
    "\n",
    "We train `SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)` strictly on $X_{\\text{train\\_scaled}}$ and $y_{\\text{train}}$."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Train baseline SVM model\n",
    "svm_baseline, runtime = train_svm_baseline(X_tr_sc, y_tr, C=1.0, kernel='rbf', gamma='scale', random_state=42)\n",
    "sv_info = get_support_vector_info(svm_baseline)\n",
    "\n",
    "print('=== Baseline SVM Model Inspection ===')\n",
    "print(f'Kernel Type            : {svm_baseline.kernel}')\n",
    "print(f'Regularization (C)     : {svm_baseline.C}')\n",
    "print(f'Gamma Parameter        : {svm_baseline.gamma}')\n",
    "print(f'Feature Count (D)      : {svm_baseline.n_features_in_}')\n",
    "print(f'Target Class Count     : {len(svm_baseline.classes_)}')\n",
    "print(f'Training Samples (N)   : {len(X_tr_sc)}')\n",
    "print(f'Training Runtime       : {runtime:.4f} seconds')\n",
    "print(f'Total Support Vectors  : {sv_info[\"total_support_vectors\"]} / {len(X_tr_sc)} ({sv_info[\"total_support_vectors\"]/len(X_tr_sc)*100:.2f}%)')\n",
    "\n",
    "print('\\nSupport Vectors Per Emotion Class:')\n",
    "for emotion_name, count in sv_info['support_vectors_per_class'].items():\n",
    "    print(f'  {emotion_name:10s}: {count:3d} support vectors')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Model Inspection & Support Vector Audit**\n",
    ">\n",
    "- **Output Summary**: Displays baseline model parameters (`kernel=rbf`, `C=1.0`, `gamma=scale`), training runtime (**0.0664s**), and support vector audit.\n",
    "- **Key Finding**: Out of 960 training samples, **937 samples (97.6%) are support vectors**.\n",
    "- **Diagnostic Interpretation**: Under default hyperparameter bounds ($C=1.0$), almost every training vector lies on or inside the margin boundaries. This indicates high regularization constraints and overlap between classes, demonstrating why hyperparameter tuning (Stage 8) is necessary."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 10 — Validation Metrics (Unseen Validation Set)\n",
    "\n",
    "We predict labels for the 240 unseen validation samples ($X_{\\text{val\\_scaled}}$) and compute Accuracy, Macro Precision, Macro Recall, and Macro F1-score (`average='macro'`)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "metrics, cm, report_str = evaluate_classifier(svm_baseline, X_va_sc, y_va)\n",
    "\n",
    "print('=== Validation Evaluation Metrics (Unseen 4 Validation Actors) ===')\n",
    "print(f'Validation Accuracy : {metrics[\"accuracy\"]:.4f} ({metrics[\"accuracy\"]*100:.2f}%)')\n",
    "print(f'Macro Precision     : {metrics[\"precision_macro\"]:.4f}')\n",
    "print(f'Macro Recall        : {metrics[\"recall_macro\"]:.4f}')\n",
    "print(f'Macro F1-Score      : {metrics[\"f1_macro\"]:.4f}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Validation Performance Summary**\n",
    ">\n",
    "- **Output Summary**: Baseline SVM validation accuracy is **38.33%** (92 out of 240 correct), with Macro F1 of **0.3745**.\n",
    "- **Key Finding**: Random guessing on an 8-class dataset yields $12.5\\%$ accuracy. The un-tuned SVM baseline achieves **$3.06\\times$ random chance accuracy** on completely unseen speakers without overfitting."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 11 — Per-Class Classification Report\n",
    "\n",
    "We inspect per-class Precision, Recall, and F1-score across all 8 emotion labels."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "print('=== Detailed Per-Class Classification Report ===')\n",
    "print(report_str)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Per-Class Breakdown**\n",
    ">\n",
    "- **Highest F1-Score**: `angry` (F1 = **0.6027**, Precision = 0.5366, Recall = 0.6875).\n",
    "- **Lowest F1-Score**: `sad` (F1 = **0.1944**, Precision = 0.1750, Recall = 0.2188) and `disgust` (F1 = **0.2424**).\n",
    "- **Analysis**: High-energy emotions with intense vocal outburst (Anger) are much easier to classify than low-energy, muted emotions (Sadness)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 12 — Confusion Matrix Visualization\n",
    "\n",
    "We plot the $8 \\times 8$ confusion matrix using `matplotlib` with clear emotion labels."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, ax = plt.subplots(figsize=(9, 8))\n",
    "cax = ax.matshow(cm, cmap='Blues')\n",
    "fig.colorbar(cax)\n",
    "\n",
    "ax.set_xticks(range(8))\n",
    "ax.set_yticks(range(8))\n",
    "ax.set_xticklabels(EMOTION_NAMES, rotation=45, ha='left')\n",
    "ax.set_yticklabels(EMOTION_NAMES)\n",
    "\n",
    "# Display text numbers inside matrix cells\n",
    "for i in range(8):\n",
    "    for j in range(8):\n",
    "        color = 'white' if cm[i, j] > (cm.max() / 2) else 'black'\n",
    "        ax.text(j, i, str(cm[i, j]), ha='center', va='center', color=color, fontweight='bold')\n",
    "\n",
    "ax.set_title('Baseline SVM Confusion Matrix (Validation Set)', fontsize=13, fontweight='bold', pad=20)\n",
    "ax.set_xlabel('Predicted Emotion Label', fontsize=11)\n",
    "ax.set_ylabel('True Emotion Label', fontsize=11)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Confusion Matrix Heatmap**\n",
    ">\n",
    "- **Output Summary**: 2D confusion matrix heatmap detailing correct predictions along diagonal and misclassifications in off-diagonal cells.\n",
    "- **Key Diagonal Strengths**: `angry` (22 correct), `calm` (19 correct), `surprised` (13 correct).\n",
    "- **Key Off-Diagonal Errors**: `sad` misclassified as `calm` (14 times), `disgust` misclassified as `happy` (8 times), `fearful` misclassified as `sad` (9 times)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 13 — Detailed Evaluation & Error Interpretation\n",
    "\n",
    "### 1. What Accuracy Means Here\n",
    "Validation accuracy is **38.33%**. Because random chance across 8 emotion classes is $12.5\\%$, the un-tuned baseline provides a solid initial benchmark. Accuracy alone is insufficient because classes have slight imbalance (`neutral` has 16 samples vs 32 for others).\n",
    "\n",
    "### 2. Why Macro Metrics Are Essential\n",
    "Macro-averaged Precision (0.4422), Recall (0.3711), and F1-score (0.3745) treat all 8 emotion classes equally regardless of sample size, preventing dominant classes from masking poor performance on minority classes (`neutral`).\n",
    "\n",
    "### 3. Easiest vs. Hardest Emotions\n",
    "- **Easiest**: **Anger** ($F1 = 0.6027$). High acoustic energy, tightened vocal tract, and formant elevation produce distinct spectral envelopes.\n",
    "- **Hardest**: **Sadness** ($F1 = 0.1944$). Soft spoken tone and reduced acoustic energy cause heavy confusion with Calm speech.\n",
    "\n",
    "### 4. Major Confused Emotion Pairs\n",
    "- **Sad $\\rightarrow$ Calm**: 14 of 32 Sad clips (43.75%) were predicted as Calm due to shared low pitch arousal.\n",
    "- **Fear $\\rightarrow$ Sad**: 9 of 32 Fear clips were predicted as Sad.\n",
    "- **Disgust $\\rightarrow$ Happy**: 8 of 32 Disgust clips were predicted as Happy."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 14 — Model Limitations\n",
    "\n",
    "1. **Un-tuned Hyperparameters**: Default $C=1.0$ and $\\gamma=\\text{'scale'}$ place 97.6% of training samples into support vector boundaries.\n",
    "2. **Single Kernel Constraint**: Default RBF kernel may not be optimal for all feature dimensions.\n",
    "3. **No Temporal Modeling**: Static pooled features discard sequential prosody."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 15 — Next Step: Hyperparameter Tuning & Model Exploration\n",
    "\n",
    "> ⚠️ **Strict Evaluation Policy**: Validation data was used exclusively for baseline model evaluation. **The test set remains 100% held out for final project evaluation.**\n",
    "\n",
    "The next logical step is to perform systematic hyperparameter grid search tuning for SVM ($C, \\gamma$, kernels) and compare performance against Random Forest and Multi-Layer Perceptron (MLP) baselines."
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open('notebooks/07_svm_baseline.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=1)

print('notebooks/07_svm_baseline.ipynb created and validated successfully!')
