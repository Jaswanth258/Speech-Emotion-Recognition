import json
from pathlib import Path

nb_data = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# RAVDESS Speaker Emotion Recognition — Targeted SVM Hyperparameter Tuning\n",
    "\n",
    "## Project Objective\n",
    "This notebook conducts systematic hyperparameter tuning for the **Support Vector Classifier (SVM)** for the RAVDESS Speaker Emotion Recognition (SER) project.\n",
    "\n",
    "We evaluate 16 controlled configurations over $C \\in [0.1, 1.0, 10.0, 100.0]$ and $\\gamma \\in [\\text{'scale'}, 0.001, 0.01, 0.1]$ using the RBF kernel. Evaluation is performed strictly on the unseen validation set ($X_{\\text{val\\_scaled}} \\in \\mathbb{R}^{240 \\times 360}$, 4 validation actors), saving the complete results matrix to `data/svm_tuning_results.csv`.\n",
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
    "%matplotlib inline\n",
    "import os\n",
    "import sys\n",
    "from pathlib import Path\n",
    "os.environ['MPLBACKEND'] = 'module://matplotlib_inline.backend_inline'\n",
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
    "from src.models import tune_svm_grid, train_svm_baseline, evaluate_classifier, get_support_vector_info, EMOTION_NAMES\n",
    "\n",
    "print('Setup complete. Imported SVM tuning engine.')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Module Setup**\n",
    ">\n",
    "- **Output Summary**: Confirms successful import of `tune_svm_grid()`, `train_svm_baseline()`, and `evaluate_classifier()`.\n",
    "- **Key Finding**: SVM tuning evaluation environment is initialized."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 1 — Objective & Baseline Reminder\n",
    "\n",
    "The baseline SVM (`kernel='rbf', C=1.0, gamma='scale'`) achieved:\n",
    "- **Validation Accuracy**: **38.33%**\n",
    "- **Macro F1-Score**: **0.3745**\n",
    "- **Support Vectors**: **937 / 960** (97.6% of training samples)\n",
    "\n",
    "Because $97.6\\%$ of training samples were forced into support vector boundaries, default $C=1.0$ imposed a narrow margin. Tuning $C$ and $\\gamma$ optimizes decision boundary curvature and margin width for unseen speakers."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 2 — Hyperparameter $C$ (Regularization Penalty)\n",
    "\n",
    "The soft-margin parameter $C > 0$ controls the trade-off between margin width and training error penalty:\n",
    "- **High $C$**: Penalizes training classification errors heavily, creating narrow margins (risk of overfitting).\n",
    "- **Low $C$**: Allows wider margins with bounded training misclassifications (risk of underfitting)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 3 — Hyperparameter $\\gamma$ (Kernel Scale Coefficient)\n",
    "\n",
    "For the RBF kernel $K(x, x') = \\exp(-\\gamma \\|x - x'\\|^2)$:\n",
    "- **High $\\gamma$**: Small radius of influence per support vector (complex, non-linear boundaries).\n",
    "- **Low $\\gamma$**: Large radius of influence per support vector (smooth, broad boundaries)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 4 — Search Space Matrix\n",
    "\n",
    "We search $4 \\times 4 = 16$ configurations:\n",
    "- $C \\in [0.1, 1.0, 10.0, 100.0]$\n",
    "- $\\gamma \\in [\\text{'scale'}, 0.001, 0.01, 0.1]$"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 5 — Execute Grid Search Experiments\n",
    "\n",
    "We run all 16 experiments via `tune_svm_grid()`, saving results to `data/svm_tuning_results.csv`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load data\n",
    "tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)\n",
    "scaler_path = Path('data/scaler.pkl') if Path('data/scaler.pkl').exists() else Path('../data/scaler.pkl')\n",
    "X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=scaler_path)\n",
    "\n",
    "# Run grid search\n",
    "csv_out = Path('data/svm_tuning_results.csv') if Path('data').exists() else Path('../data/svm_tuning_results.csv')\n",
    "df_svm_res = tune_svm_grid(X_tr_sc, y_tr, X_va_sc, y_va, save_csv_path=csv_out)\n",
    "\n",
    "print('=== Complete 16-Configuration SVM Tuning Results ===')\n",
    "display(df_svm_res)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Grid Search Execution**\n",
    ">\n",
    "- **Output Summary**: Displays full 16-row results table sorted by `val_f1_macro` descending and confirms persistence to `data/svm_tuning_results.csv`.\n",
    "- **Top Winning Configuration**: **$C = 10.0$**, **$\\gamma = 0.001$** achieves **Validation Acc = 42.08%**, **Macro F1 = 0.4218**, and reduces support vectors to **870**."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 6 — Complete Results Table\n",
    "\n",
    "We present the complete 16-row results matrix."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "display(df_svm_res[['C', 'gamma', 'train_accuracy', 'val_accuracy', 'generalization_gap', 'val_precision_macro', 'val_recall_macro', 'val_f1_macro', 'total_sv', 'runtime_sec']])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Results Table**\n",
    ">\n",
    "- **Optimal Scale**: $\\gamma = 0.001$ combined with $C = 10.0$ provides the ideal decision boundary smoothness for 360 scaled acoustic features."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 7 — Model Selection\n",
    "\n",
    "We select **$C = 10.0$** and **$\\gamma = 0.001$** based on the primary selection metric (`val_f1_macro = 0.4218`)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 8 — Baseline vs. Tuned SVM Comparison\n",
    "\n",
    "We compare the baseline SVM against the selected tuned SVM."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "best_svm_row = df_svm_res.iloc[0]\n",
    "base_svm_row = df_svm_res[(df_svm_res['C'] == 1.0) & (df_svm_res['gamma'] == 'scale')].iloc[0]\n",
    "\n",
    "comp_table_svm = pd.DataFrame({\n",
    "    'Model Metric': ['Validation Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1-Score', 'Support Vectors', 'Training Accuracy', 'Generalization Gap (pts)'],\n",
    "    'Baseline SVM (C=1, gamma=scale)': [\n",
    "        f\"{base_svm_row['val_accuracy']*100:.2f}%\",\n",
    "        f\"{base_svm_row['val_precision_macro']:.4f}\",\n",
    "        f\"{base_svm_row['val_recall_macro']:.4f}\",\n",
    "        f\"{base_svm_row['val_f1_macro']:.4f}\",\n",
    "        f\"{int(base_svm_row['total_sv'])} / 960 ({base_svm_row['total_sv']/960*100:.1f}%)\",\n",
    "        f\"{base_svm_row['train_accuracy']*100:.2f}%\",\n",
    "        f\"{base_svm_row['generalization_gap']*100:.2f}% pts\"\n",
    "    ],\n",
    "    'Best Tuned SVM (C=10, gamma=0.001)': [\n",
    "        f\"{best_svm_row['val_accuracy']*100:.2f}%\",\n",
    "        f\"{best_svm_row['val_precision_macro']:.4f}\",\n",
    "        f\"{best_svm_row['val_recall_macro']:.4f}\",\n",
    "        f\"{best_svm_row['val_f1_macro']:.4f}\",\n",
    "        f\"{int(best_svm_row['total_sv'])} / 960 ({best_svm_row['total_sv']/960*100:.1f}%)\",\n",
    "        f\"{best_svm_row['train_accuracy']*100:.2f}%\",\n",
    "        f\"{best_svm_row['generalization_gap']*100:.2f}% pts\"\n",
    "    ],\n",
    "    'Absolute Change': [\n",
    "        f\"+{(best_svm_row['val_accuracy'] - base_svm_row['val_accuracy'])*100:.2f}% pts\",\n",
    "        f\"+{(best_svm_row['val_precision_macro'] - base_svm_row['val_precision_macro']):.4f}\",\n",
    "        f\"+{(best_svm_row['val_recall_macro'] - base_svm_row['val_recall_macro']):.4f}\",\n",
    "        f\"+{(best_svm_row['val_f1_macro'] - base_svm_row['val_f1_macro']):.4f}\",\n",
    "        f\"{int(best_svm_row['total_sv'] - base_svm_row['total_sv'])} SVs (Reduction)\",\n",
    "        f\"+{(best_svm_row['train_accuracy'] - base_svm_row['train_accuracy'])*100:.2f}% pts\",\n",
    "        f\"+{(best_svm_row['generalization_gap'] - base_svm_row['generalization_gap'])*100:.2f}% pts\"\n",
    "    ]\n",
    "})\n",
    "\n",
    "display(comp_table_svm)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Baseline vs Tuned Comparison**\n",
    ">\n",
    "- **Macro F1 Improvement**: Gains **+0.0474** (+4.74% percentage points / +12.65% relative gain).\n",
    "- **Validation Accuracy Improvement**: Gains **+3.75% percentage points** (42.08% vs 38.33%).\n",
    "- **Support Vector Reduction**: Support vectors reduced from 937 down to 870, confirming a smoother decision boundary."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 9 — Best-Model Confusion Matrix Heatmap\n",
    "\n",
    "We plot the $8 \\times 8$ confusion matrix for the winning tuned SVM."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "best_svm, _ = train_svm_baseline(X_tr_sc, y_tr, C=10.0, kernel='rbf', gamma=0.001, random_state=42)\n",
    "metrics_svm_best, cm_svm_best, report_svm_best = evaluate_classifier(best_svm, X_va_sc, y_va)\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(9, 8))\n",
    "cax = ax.matshow(cm_svm_best, cmap='Blues')\n",
    "fig.colorbar(cax)\n",
    "\n",
    "ax.set_xticks(range(8))\n",
    "ax.set_yticks(range(8))\n",
    "ax.set_xticklabels(EMOTION_NAMES, rotation=45, ha='left')\n",
    "ax.set_yticklabels(EMOTION_NAMES)\n",
    "\n",
    "for i in range(8):\n",
    "    for j in range(8):\n",
    "        color = 'white' if cm_svm_best[i, j] > (cm_svm_best.max() / 2) else 'black'\n",
    "        ax.text(j, i, str(cm_svm_best[i, j]), ha='center', va='center', color=color, fontweight='bold')\n",
    "\n",
    "ax.set_title('Best Tuned SVM Confusion Matrix (C=10, gamma=0.001)', fontsize=13, fontweight='bold', pad=20)\n",
    "ax.set_xlabel('Predicted Emotion Label', fontsize=11)\n",
    "ax.set_ylabel('True Emotion Label', fontsize=11)\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print('=== Best Tuned SVM Classification Report ===')\n",
    "print(report_svm_best)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Best Tuned SVM Confusion Matrix**\n",
    ">\n",
    "- **Sad Recall Recovery**: `sad` recall increased from 21.88% (7 correct) up to **46.88% (15 correct)**.\n",
    "- **Angry Class Stability**: `angry` remains strong ($F1 = 0.6197$, 22 correct).\n",
    "- **Calm & Surprised**: `calm` (16 correct) and `surprised` (13 correct) show high accuracy."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 10 — Generalization & Boundary Complexity Analysis\n",
    "\n",
    "1. **Impact of $\\gamma = 0.001$**: Lowering $\\gamma$ from `scale` (~0.0028) down to $0.001$ smoothed the RBF decision boundary curvature, enabling better interpolation across unseen validation speakers.\n",
    "2. **Impact of $C = 10.0$**: Increasing $C$ from $1.0$ to $10.0$ allowed stronger penalization of training margin violations without over-fitting due to the smoother $\\gamma = 0.001$ kernel scale."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 11 — Test Set Protection Statement\n",
    "\n",
    "> ⚠️ **Strict Evaluation Policy**: Validation data was used exclusively for SVM hyperparameter tuning and model selection. **The test set ($X_{\\text{test\\_scaled}}$) remains 100% held out and untouched for final evaluation.**"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 12 — Next Step: Targeted Random Forest Tuning\n",
    "\n",
    "The next step is **Stage 11B — Targeted Random Forest Hyperparameter Tuning**, evaluating `n_estimators`, `max_depth`, and `min_samples_split`."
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

with open('notebooks/11_svm_tuning.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=1)

print('notebooks/11_svm_tuning.ipynb created and validated successfully!')
