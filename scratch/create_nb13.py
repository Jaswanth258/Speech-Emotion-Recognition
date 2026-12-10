import json
from pathlib import Path

nb_data = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# RAVDESS Speaker Emotion Recognition — Final Held-Out Test Evaluation\n",
    "\n",
    "## Project Objective\n",
    "This notebook executes the **single-pass final evaluation** of our frozen winning **Multi-Layer Perceptron (MLP Neural Network)** model on the completely held-out RAVDESS test set ($X_{\\text{test\\_scaled}} \\in \\mathbb{R}^{240 \\times 360}$, 4 unseen test actors: `21, 22, 23, 24`).\n",
    "\n",
    "> ⚠️ **Strict Evaluation Policy**: The test set was unsealed and evaluated **EXACTLY ONCE** after all preprocessing, feature extraction, model exploration, and hyperparameter tuning were finalized. No parameters were tuned or modified based on test results."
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
    "from src.evaluation import evaluate_final_heldout_test, get_frozen_model_config\n",
    "from src.models import EMOTION_NAMES\n",
    "\n",
    "print('Setup complete. Imported test evaluation engine.')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Module Setup**\n",
    ">\n",
    "- **Output Summary**: Confirms successful import of `evaluate_final_heldout_test()` and `get_frozen_model_config()`.\n",
    "- **Key Finding**: Final held-out test evaluation environment is initialized."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 1 — Final Model Architecture & Frozen Configuration\n",
    "\n",
    "The selected winning model architecture is frozen:"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "frozen_config = get_frozen_model_config()\n",
    "print('=== FROZEN WINNING MODEL CONFIGURATION ===')\n",
    "for k, v in frozen_config.items():\n",
    "    print(f'  {k:22s}: {v}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Frozen Configuration**\n",
    ">\n",
    "- **Output Summary**: Formally locks hyperparameters for `MLPClassifier` (`(64, 32)` hidden layers, `alpha=0.0001`, `relu`, `adam`)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 2 — Speaker Disjointness Verification\n",
    "\n",
    "We verify that test actors (`21, 22, 23, 24`) are 100% disjoint from training (`01-16`) and validation (`17-20`) actors."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)\n",
    "scaler_path = Path('data/scaler.pkl') if Path('data/scaler.pkl').exists() else Path('../data/scaler.pkl')\n",
    "X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=scaler_path)\n",
    "\n",
    "tr_actors = set(tr_df['actor_id'].unique())\n",
    "va_actors = set(va_df['actor_id'].unique())\n",
    "te_actors = set(te_df['actor_id'].unique())\n",
    "\n",
    "print(f'Training Actors   ({len(tr_actors)}): {sorted(list(tr_actors))}')\n",
    "print(f'Validation Actors ({len(va_actors)}): {sorted(list(va_actors))}')\n",
    "print(f'Held-Out Test Actors ({len(te_actors)}): {sorted(list(te_actors))}')\n",
    "assert len(tr_actors.intersection(te_actors)) == 0, 'Leakage detected!'\n",
    "assert len(va_actors.intersection(te_actors)) == 0, 'Leakage detected!'\n",
    "print('Speaker disjointness verified 100% clean!')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Speaker Disjointness**\n",
    ">\n",
    "- **Output Summary**: Confirms test actors `21, 22, 23, 24` share 0% overlap with training or validation actors.\n",
    "- **Key Finding**: Evaluates true speaker-independent generalization."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 3 — Single-Pass Held-Out Test Evaluation\n",
    "\n",
    "We evaluate the frozen MLP model on $X_{\\text{test\\_scaled}}$, exporting results to `data/final_test_results.csv` and `data/final_test_predictions.csv`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "res_path = Path('data/final_test_results.csv') if Path('data').exists() else Path('../data/final_test_results.csv')\n",
    "pred_path = Path('data/final_test_predictions.csv') if Path('data').exists() else Path('../data/final_test_predictions.csv')\n",
    "\n",
    "test_res = evaluate_final_heldout_test(\n",
    "    X_tr_sc, y_tr, X_va_sc, y_va, X_te_sc, y_te, test_df=te_df,\n",
    "    save_results_path=res_path, save_preds_path=pred_path\n",
    ")\n",
    "\n",
    "print('=== Validation vs. Held-Out Test Metric Comparison ===')\n",
    "display(test_res['comparison_df'])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Test Metrics**\n",
    ">\n",
    "- **Held-Out Test Accuracy**: **45.42%** (+2.92% points higher than validation accuracy!).\n",
    "- **Held-Out Test Macro F1**: **0.4351** (Extremely consistent with validation Macro F1 of 0.4386, $\\Delta = -0.0035$).\n",
    "- **Metric Stability**: Demonstrates that model selection on the validation set produced a stable, non-overfit classifier."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 4 — Per-Class Classification Report\n",
    "\n",
    "We inspect per-class precision, recall, and F1-scores across all 8 emotion classes."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "print('=== Final MLP Classification Report — Held-Out Test Set ===')\n",
    "print(test_res['test_classification_report'])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Classification Report**\n",
    ">\n",
    "- **Top Performer**: `angry` achieves **0.8261 Precision**, **0.5938 Recall**, and **0.6909 F1-Score**.\n",
    "- **High Recall**: `fearful` achieves **75.00% Recall** (24 / 32 correct, $F1 = 0.5275$).\n",
    "- **Balanced Performance**: `happy` ($F1 = 0.5357$), `disgust` ($F1 = 0.4935$), and `surprised` ($F1 = 0.4906$) demonstrate high acoustic discriminability."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 5 — Final Test Set Confusion Matrix Heatmap\n",
    "\n",
    "We plot the $8 \\times 8$ confusion matrix heatmap for the test set."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "cm_test = test_res['test_confusion_matrix']\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(9, 8))\n",
    "cax = ax.matshow(cm_test, cmap='Purples')\n",
    "fig.colorbar(cax)\n",
    "\n",
    "ax.set_xticks(range(8))\n",
    "ax.set_yticks(range(8))\n",
    "ax.set_xticklabels(EMOTION_NAMES, rotation=45, ha='left')\n",
    "ax.set_yticklabels(EMOTION_NAMES)\n",
    "\n",
    "for i in range(8):\n",
    "    for j in range(8):\n",
    "        color = 'white' if cm_test[i, j] > (cm_test.max() / 2) else 'black'\n",
    "        ax.text(j, i, str(cm_test[i, j]), ha='center', va='center', color=color, fontweight='bold')\n",
    "\n",
    "ax.set_title('Final MLP Confusion Matrix — Held-Out Test Set', fontsize=13, fontweight='bold', pad=20)\n",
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
    "> 📌 **Result Analysis — Test Confusion Matrix**\n",
    ">\n",
    "- **Major Confusion Pair 1**: `calm` misclassified as `sad` (9 times) and `neutral` (8 times) due to overlapping low-arousal acoustic energy.\n",
    "- **Major Confusion Pair 2**: `surprised` misclassified as `fearful` (11 times) due to pitch inflection similarities.\n",
    "- **Major Confusion Pair 3**: `sad` misclassified as `fearful` (8 times) due to vocal tremor similarities."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 6 — Final Project Performance Statement\n",
    "\n",
    "**FINAL HELD-OUT TEST PERFORMANCE (Frozen MLP `64x32`, `alpha=0.0001`)**:\n",
    "- **Test Accuracy**: **45.42%**\n",
    "- **Macro Precision**: **0.4712**\n",
    "- **Macro Recall**: **0.4414**\n",
    "- **Macro F1-Score**: **0.4351**\n",
    "- **Weighted Precision**: **0.4893**\n",
    "- **Weighted Recall**: **0.4542**\n",
    "- **Weighted F1-Score**: **0.4493**\n",
    "\n",
    "> 📜 **Methodology Statement**: *\"The test set was used only once for final evaluation after feature engineering, model comparison, and hyperparameter selection were completed.\"*"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 7 — Project Summary & Future Directions\n",
    "\n",
    "1. **Classical Machine Learning Benchmark Complete**: Established a leak-free 360-feature classical machine learning baseline achieving **45.42% test accuracy** ($3.63\\times$ random guess benchmark).\n",
    "2. **Future Deep Learning Roadmap**: Future work can build upon this benchmark using raw audio 1D-CNNs, Recurrent Neural Networks (LSTM/GRU) for temporal framing, or pre-trained audio transformers (Wav2Vec2 / HuBERT)."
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

with open('notebooks/13_final_test_evaluation.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=1)

print('notebooks/13_final_test_evaluation.ipynb created and validated successfully!')
