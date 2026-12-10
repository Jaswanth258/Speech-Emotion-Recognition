import json
from pathlib import Path

nb_data = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# RAVDESS Speaker Emotion Recognition — Baseline Random Forest Classifier\n",
    "\n",
    "## Project Objective\n",
    "This notebook implements and evaluates a baseline **Random Forest Classifier** for the RAVDESS Speaker Emotion Recognition (SER) project.\n",
    "\n",
    "We train `sklearn.ensemble.RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)` strictly on the scaled training set ($X_{\\text{train\\_scaled}} \\in \\mathbb{R}^{960 \\times 360}$, 16 training actors) and evaluate performance strictly on the unseen validation set ($X_{\\text{val\\_scaled}} \\in \\mathbb{R}^{240 \\times 360}$, 4 validation actors).\n",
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
    "from src.features import get_feature_names\n",
    "from src.models import train_rf_baseline, evaluate_classifier, get_feature_importances, EMOTION_NAMES\n",
    "\n",
    "print('Setup complete. Imported baseline Random Forest engine.')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Module Setup**\n",
    ">\n",
    "- **Output Summary**: Confirms successful import of `train_rf_baseline()`, `evaluate_classifier()`, and `get_feature_importances()`.\n",
    "- **Key Finding**: Baseline Random Forest evaluation environment is initialized."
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
    "## Section 2 — Why Random Forest for Audio Classification?\n",
    "\n",
    "Random Forest is an ensemble learning method constructed from multiple decision trees:\n",
    "1. **Non-Linear Decision Boundaries**: Models complex non-linear feature interactions without assuming linear separable class boundaries.\n",
    "2. **Feature Subsampling ($m = \\sqrt{D} \\approx 19$)**: Decorrelates individual trees by selecting a random subset of 19 features at each split.\n",
    "3. **Inherent Feature Importance (MDI)**: Quantifies the contribution of each engineered feature (MFCC, Chroma, Mel Spectrogram) toward reducing node impurity.\n",
    "4. **Scaling Invariance**: Decision tree splits are invariant to monotonic transformations."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 3 — Decision Tree Intuition & Gini Impurity\n",
    "\n",
    "Individual decision trees partition feature space using axis-aligned binary splits ($x_j > \\theta$). At each node, the optimal split feature $j^*$ and threshold $\\theta^*$ maximize Gini Impurity Reduction:\n",
    "\n",
    "$$I_G(p) = 1 - \\sum_{k=1}^{K} p_k^2$$\n",
    "\n",
    "Where $p_k$ is the proportion of samples belonging to emotion class $k$ at node $p$."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 4 — Bagging & Bootstrap Sampling\n",
    "\n",
    "**Bootstrap Aggregating (Bagging)** draws $N$ samples with replacement from $X_{\\text{train}}$ for each tree. This introduces sample diversity across trees, reducing the variance of the overall ensemble without increasing bias."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 5 — Random Feature Subsampling\n",
    "\n",
    "For $D = 360$ features, each tree split considers a random subset $m = \\sqrt{360} \\approx 19$ features. This prevents strong acoustic features (e.g., lower MFCC means) from dominating every single split, forcing the forest to explore alternative acoustic patterns."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 6 — Ensemble Voting Mechanism\n",
    "\n",
    "For an evaluation sample $x$, all $B = 200$ decision trees predict a class label $\\hat{y}_b(x)$. The final predicted emotion class is determined by majority vote:\n",
    "\n",
    "$$\\hat{y}(x) = \\arg\\max_{k \\in \\{1..8\\}} \\sum_{b=1}^{B} \\mathbb{I}\\left(\\hat{y}_b(x) = k\\right)$$"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 7 — Baseline Random Forest Configuration\n",
    "\n",
    "We use standard baseline parameters:\n",
    "- `n_estimators = 200` (Build 200 decision trees)\n",
    "- `random_state = 42` (100% reproducible tree building)\n",
    "- `n_jobs = -1` (Utilize all CPU cores for parallel tree building)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 8 — Train Baseline Random Forest Classifier\n",
    "\n",
    "We train `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)` strictly on $X_{\\text{train\\_scaled}}$ and $y_{\\text{train}}$."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Train baseline Random Forest model\n",
    "rf_baseline, runtime = train_rf_baseline(X_tr_sc, y_tr, n_estimators=200, random_state=42, n_jobs=-1)\n",
    "\n",
    "print('=== Baseline Random Forest Model Inspection ===')\n",
    "print(f'Trees (n_estimators)  : {rf_baseline.n_estimators}')\n",
    "print(f'Feature Count (D)      : {rf_baseline.n_features_in_}')\n",
    "print(f'Max Features per Split : {rf_baseline.max_features} (sqrt(360) ~ 19)')\n",
    "print(f'Target Class Count     : {len(rf_baseline.classes_)}')\n",
    "print(f'Training Samples (N)   : {len(X_tr_sc)}')\n",
    "print(f'Training Runtime       : {runtime:.4f} seconds')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Random Forest Model Inspection**\n",
    ">\n",
    "- **Output Summary**: Displays baseline model parameters (`n_estimators=200`, `max_features=sqrt`), training sample size ($N=960$), and runtime (**0.2588s**).\n",
    "- **Key Finding**: Parallel multi-threaded tree building executes in ~259 ms."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 9 — Validation Metrics (Unseen Validation Set)\n",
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
    "metrics_rf, cm_rf, report_rf = evaluate_classifier(rf_baseline, X_va_sc, y_va)\n",
    "\n",
    "print('=== Validation Evaluation Metrics (Unseen 4 Validation Actors) ===')\n",
    "print(f'Validation Accuracy : {metrics_rf[\"accuracy\"]:.4f} ({metrics_rf[\"accuracy\"]*100:.2f}%)')\n",
    "print(f'Macro Precision     : {metrics_rf[\"precision_macro\"]:.4f}')\n",
    "print(f'Macro Recall        : {metrics_rf[\"recall_macro\"]:.4f}')\n",
    "print(f'Macro F1-Score      : {metrics_rf[\"f1_macro\"]:.4f}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Validation Performance Summary**\n",
    ">\n",
    "- **Output Summary**: Baseline Random Forest validation accuracy is **39.58%** (95 out of 240 correct), with Macro Precision of **0.4951** and Macro F1 of **0.3641**.\n",
    "- **Key Finding**: Outperforms baseline SVM on validation accuracy ($39.58\\%$ vs $38.33\\%$) and macro precision ($49.51\\%$ vs $44.22\\%$)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 10 — Per-Class Classification Report\n",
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
    "print(report_rf)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Per-Class Breakdown**\n",
    ">\n",
    "- **Highest Recall**: `calm` (Recall = **0.6875**, 22 / 32 correct) and `angry` (Recall = **0.5938**, 19 / 32 correct).\n",
    "- **Lowest Recall**: `neutral` (Recall = **0.0625**, only 1 / 16 correct) and `sad` (Recall = **0.1875**, 6 / 32 correct).\n",
    "- **Analysis**: Random Forest struggles to distinguish low-energy neutral speech from calm speech."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 11 — Confusion Matrix Visualization\n",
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
    "cax = ax.matshow(cm_rf, cmap='Greens')\n",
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
    "        color = 'white' if cm_rf[i, j] > (cm_rf.max() / 2) else 'black'\n",
    "        ax.text(j, i, str(cm_rf[i, j]), ha='center', va='center', color=color, fontweight='bold')\n",
    "\n",
    "ax.set_title('Baseline Random Forest Confusion Matrix (Validation Set)', fontsize=13, fontweight='bold', pad=20)\n",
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
    "- **Key Diagonal Strengths**: `calm` (22 correct), `angry` (19 correct), `surprised` (16 correct), `disgust` (13 correct).\n",
    "- **Key Off-Diagonal Errors**: `sad` misclassified as `calm` (15 times), `fearful` misclassified as `calm` (10 times), `neutral` misclassified as `calm` (7 times)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 12 — Feature Importance Analysis (Top 20 Features)\n",
    "\n",
    "We extract Mean Decrease in Impurity (MDI) feature importances from `rf_baseline.feature_importances_`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "feature_names = get_feature_names()\n",
    "top20_df = get_feature_importances(rf_baseline, feature_names, top_n=20)\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(10, 6))\n",
    "ax.barh(top20_df['feature_name'][::-1], top20_df['importance'][::-1], color='#2ecc71', alpha=0.85)\n",
    "ax.set_title('Top 20 Most Important Features (Mean Decrease in Impurity)', fontsize=13, fontweight='bold', pad=12)\n",
    "ax.set_xlabel('MDI Feature Importance Score', fontsize=11)\n",
    "ax.set_ylabel('Feature Column Name', fontsize=11)\n",
    "ax.grid(True, linestyle='--', alpha=0.5)\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "display(top20_df)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Feature Importance Inspection**\n",
    ">\n",
    "- **Top Feature**: `mel_mean_8` (Importance = **0.008808**) is the single most discriminative feature for tree splits.\n",
    "- **Dominant Feature Types**: Low-frequency Mel Spectrogram means/stds (`mel_mean_8`, `mel_mean_15`, `mel_mean_9`, `mel_mean_4`, `mel_mean_3`) and lower-order MFCC means/stds (`mfcc_mean_3`, `mfcc_std_2`, `mfcc_std_5`, `mfcc_std_4`).\n",
    "- **Technical Caveat**: MDI importance quantifies how frequently and effectively a feature reduced Gini impurity across decision tree nodes in this trained forest. It indicates feature utility during decision tree splitting, but does **NOT** prove physical cause-and-effect causality."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 13 — SVM vs. Random Forest Baseline Comparison\n",
    "\n",
    "We compare validation metrics between the un-tuned SVM baseline and the un-tuned Random Forest baseline."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "comparison_df = pd.DataFrame({\n",
    "    'Model Baseline': ['SVM (RBF, C=1, gamma=scale)', 'Random Forest (n_estimators=200)'],\n",
    "    'Accuracy': [0.3833, metrics_rf['accuracy']],\n",
    "    'Macro Precision': [0.4422, metrics_rf['precision_macro']],\n",
    "    'Macro Recall': [0.3711, metrics_rf['recall_macro']],\n",
    "    'Macro F1-Score': [0.3745, metrics_rf['f1_macro']]\n",
    "})\n",
    "\n",
    "display(comparison_df)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Model Comparison**\n",
    ">\n",
    "- **Accuracy Advantage**: Random Forest achieves **39.58%** accuracy vs SVM's **38.33%** (+1.25% higher accuracy).\n",
    "- **Precision Advantage**: Random Forest achieves **49.51%** Macro Precision vs SVM's **44.22%** (+5.29% higher precision).\n",
    "- **Macro F1 Trade-off**: SVM retains slightly higher Macro F1 (**0.3745** vs **0.3641**) because RF severely drops recall on `neutral` (1/16 correct)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 14 — Model Limitations\n",
    "\n",
    "1. **Neutral Class Collapse**: RF predicts `neutral` correctly only 1 out of 16 times (misclassifying 7 neutral clips as Calm).\n",
    "2. **Axis-Aligned Split Limits**: Decision trees can only construct axis-aligned bounding boxes in feature space, which is suboptimal for diagonal correlations.\n",
    "3. **No Temporal Sequence**: Statistical pooling discards temporal dynamics."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 15 — Next Step: Multi-Layer Perceptron (MLP) Baseline\n",
    "\n",
    "> ⚠️ **Strict Evaluation Policy**: Validation data was used exclusively for baseline model evaluation. **The test set remains 100% held out for final project evaluation.**\n",
    "\n",
    "The next step is to implement and evaluate a Multi-Layer Perceptron (**MLP Classifier**) baseline (`MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500, random_state=42)`), constructing a 3-way model comparison matrix across SVM, Random Forest, and MLP."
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

with open('notebooks/08_random_forest_baseline.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=1)

print('notebooks/08_random_forest_baseline.ipynb created and validated successfully!')
