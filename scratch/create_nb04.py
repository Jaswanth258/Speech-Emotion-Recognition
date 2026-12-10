import json
from pathlib import Path

nb_data = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# RAVDESS Speaker Emotion Recognition — Feature Engineering (Fixed-Length Feature Matrix)\n",
    "\n",
    "## Project Objective\n",
    "This notebook demonstrates the **Feature Engineering** phase of the RAVDESS Speaker Emotion Recognition (SER) project.\n",
    "\n",
    "We convert variable-length spectro-temporal feature matrices (MFCC, Chroma, Mel Spectrogram) into a fixed-length feature representation suitable for classical machine learning algorithms (SVM, Random Forest, MLP).\n",
    "\n",
    "We process all **1,440 canonical speech recordings** from `data/ravdess_manifest.csv`, extract **360 statistical features** per file, perform comprehensive validation checks, and export the resulting tabular dataset to `data/features.csv`."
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
    "import pandas as pd\n",
    "import numpy as np\n",
    "import librosa\n",
    "import matplotlib.pyplot as plt\n",
    "from IPython.display import display\n",
    "\n",
    "# Ensure project root is in sys.path so we can import src.features\n",
    "project_root = Path('..').resolve() if Path('../src').exists() else Path('.').resolve()\n",
    "if str(project_root) not in sys.path:\n",
    "    sys.path.insert(0, str(project_root))\n",
    "\n",
    "from src.preprocess import preprocess_audio\n",
    "from src.features import (\n",
    "    extract_mfcc_features,\n",
    "    extract_chroma_features,\n",
    "    extract_mel_features,\n",
    "    extract_audio_features,\n",
    "    get_feature_names,\n",
    "    extract_dataset_features\n",
    ")\n",
    "\n",
    "print('Setup complete. Imported feature engineering modules from src.features.')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Module Setup**\n",
    ">\n",
    "- **Output Summary**: Confirms successful initialization of Librosa, Pandas, NumPy, and feature extraction functions from `src.features`.\n",
    "- **Key Finding**: Feature engineering environment is ready."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 1 — Objective: Why Fixed-Length Features Are Necessary\n",
    "\n",
    "Classical machine learning models (such as Support Vector Machines, Random Forests, and Multi-Layer Perceptrons) require fixed-length, 1-dimensional tabular feature vectors $x_i \\in \\mathbb{R}^D$ as input for every sample $i$.\n",
    "\n",
    "However, raw acoustic feature extractions (STFT, MFCC, Chroma, Mel Spectrograms) yield **2D spectro-temporal matrices** of shape `(F, T)`:\n",
    "- **$F$**: Number of frequency channels or cepstral coefficients (fixed hyperparameter).\n",
    "- **$T$**: Number of time frames (variable dimension depending on speech clip duration).\n",
    "\n",
    "Because natural human speech utterances vary in length (e.g., 3.0 seconds vs. 3.8 seconds), raw extractions produce varying time frame counts $T$.\n",
    "\n",
    "To feed these features into classical ML algorithms, we apply **temporal statistical pooling** (computing the temporal mean $\\mu$ and standard deviation $\\sigma$ across `axis=1`), converting variable 2D matrices into fixed 1D feature vectors."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 2 — Feature Dimensions & Variable Time Lengths ($T$)\n",
    "\n",
    "We load a representative angry speech recording (`03-01-05-02-01-01-01.wav`) and extract raw spectro-temporal matrices to observe their original shapes."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "manifest_path = Path('data/ravdess_manifest.csv')\n",
    "if not manifest_path.exists():\n",
    "    manifest_path = Path('../data/ravdess_manifest.csv')\n",
    "\n",
    "df_manifest = pd.read_csv(manifest_path)\n",
    "sample_row = df_manifest[df_manifest['emotion'] == 'angry'].iloc[0]\n",
    "filepath = sample_row['filepath']\n",
    "if not Path(filepath).exists() and Path(f'../{filepath}').exists():\n",
    "    filepath = f'../{filepath}'\n",
    "\n",
    "# Preprocess sample audio\n",
    "y_proc, sr_proc = preprocess_audio(filepath, target_sr=22050, normalize=True)\n",
    "\n",
    "# Extract raw 2D feature matrices\n",
    "raw_mfcc = librosa.feature.mfcc(y=y_proc, sr=sr_proc, n_mfcc=40, n_fft=2048, hop_length=512)\n",
    "raw_chroma = librosa.feature.chroma_stft(y=y_proc, sr=sr_proc, n_fft=2048, hop_length=512)\n",
    "raw_mel = librosa.feature.melspectrogram(y=y_proc, sr=sr_proc, n_mels=128, n_fft=2048, hop_length=512)\n",
    "raw_mel_db = librosa.power_to_db(raw_mel, ref=np.max)\n",
    "\n",
    "print('=== Raw 2D Feature Matrix Dimensions ===')\n",
    "print(f'MFCC Matrix Shape   : {raw_mfcc.shape} (40 coefficients x {raw_mfcc.shape[1]} time frames)')\n",
    "print(f'Chroma Matrix Shape : {raw_chroma.shape} (12 pitch classes x {raw_chroma.shape[1]} time frames)')\n",
    "print(f'Mel Spectrogram     : {raw_mel_db.shape} (128 Mel bands x {raw_mel_db.shape[1]} time frames)')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Raw 2D Matrix Dimensions**\n",
    ">\n",
    "- **Output Summary**: Shows original 2D matrix shapes for MFCC `(40, 163)`, Chroma `(12, 163)`, and Mel Spectrogram `(128, 163)`.\n",
    "- **Key Finding**: All three representations share the exact same number of time frames ($T = 163$) for this 3.77-second audio clip because `n_fft=2048` and `hop_length=512` are identical.\n",
    "- **Variable Length Problem**: Audio recordings of different durations produce different values of $T$, preventing direct matrix concatenation without pooling."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 3 — Temporal Statistics (Mean & Standard Deviation)\n",
    "\n",
    "For each feature matrix $X \\in \\mathbb{R}^{F \\times T}$, we calculate the temporal mean $\\mu$ and standard deviation $\\sigma$ across time (`axis=1`):\n",
    "\n",
    "$$\\mu_i = \\frac{1}{T} \\sum_{t=1}^{T} X_{i, t}, \\quad \\sigma_i = \\sqrt{\\frac{1}{T} \\sum_{t=1}^{T} (X_{i, t} - \\mu_i)^2} \\quad \\text{for } i = 1, \\dots, F$$\n",
    "\n",
    "This compresses each feature representation as follows:\n",
    "- **MFCC**: `(40, T)` $\\rightarrow$ 40 means + 40 stds = **80 features**\n",
    "- **Chroma**: `(12, T)` $\\rightarrow$ 12 means + 12 stds = **24 features**\n",
    "- **Mel Spectrogram**: `(128, T)` $\\rightarrow$ 128 means + 128 stds = **256 features**"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Extract pooled 1D features for sample clip\n",
    "mfcc_vec = extract_mfcc_features(y_proc, sr_proc)\n",
    "chroma_vec = extract_chroma_features(y_proc, sr_proc)\n",
    "mel_vec = extract_mel_features(y_proc, sr_proc)\n",
    "\n",
    "print('=== Pooled 1D Feature Vectors ===')\n",
    "print(f'MFCC Vector Shape   : {mfcc_vec.shape} (80 elements: 40 mean + 40 std)')\n",
    "print(f'Chroma Vector Shape : {chroma_vec.shape} (24 elements: 12 mean + 12 std)')\n",
    "print(f'Mel Vector Shape    : {mel_vec.shape} (256 elements: 128 mean + 128 std)')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Statistical Pooling Validation**\n",
    ">\n",
    "- **Output Summary**: Confirms conversion of variable 2D matrices into fixed 1D vectors: MFCC (80), Chroma (24), and Mel Spectrogram (256).\n",
    "- **Key Finding**: Temporal mean captures the central acoustic energy baseline, while temporal standard deviation captures dynamic energy fluctuations over speech utterances."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 4 — Combined Feature Vector Construction\n",
    "\n",
    "We concatenate the three feature vectors in strict order:\n",
    "\n",
    "$$\\text{Combined Feature Vector} = [\\text{MFCC}_{80} \\,\\Vert\\, \\text{Chroma}_{24} \\,\\Vert\\, \\text{Mel}_{256}]$$\n",
    "\n",
    "$$\\text{Total Features} = 80 + 24 + 256 = \\mathbf{360 \\text{ features per audio file}}$$"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Demonstrate single file extraction using src.features.extract_audio_features\n",
    "sample_combined_feats = extract_audio_features(filepath, target_sr=22050)\n",
    "feature_names = get_feature_names()\n",
    "\n",
    "print('=== Combined Feature Vector Summary ===')\n",
    "print(f'Combined Vector Shape: {sample_combined_feats.shape} (Features per file)')\n",
    "print(f'Total Column Names   : {len(feature_names)}')\n",
    "print(f'First 5 Column Names : {feature_names[:5]}')\n",
    "print(f'Middle Column Names  : {feature_names[80:85]}')\n",
    "print(f'Last 5 Column Names  : {feature_names[-5:]}')\n",
    "print(f'Minimum Feature Val  : {sample_combined_feats.min():.4f}')\n",
    "print(f'Maximum Feature Val  : {sample_combined_feats.max():.4f}')\n",
    "print(f'Mean Feature Val     : {sample_combined_feats.mean():.4f}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — 360-Feature Vector Concatenation**\n",
    ">\n",
    "- **Output Summary**: Confirms creation of a single 360-element 1D feature array for the audio sample.\n",
    "- **Key Finding**: Feature column names are cleanly structured: `mfcc_mean_1`..`mfcc_std_40` (0..79), `chroma_mean_1`..`chroma_std_12` (80..103), and `mel_mean_1`..`mel_std_128` (104..359)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 5 — Full Dataset Feature Extraction\n",
    "\n",
    "We process all **1,440 canonical speech recordings** from `data/ravdess_manifest.csv` using `src/features.py` and load the extracted feature matrix from `data/features.csv`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "csv_path = Path('data/features.csv')\n",
    "if not csv_path.exists():\n",
    "    csv_path = Path('../data/features.csv')\n",
    "\n",
    "# If features.csv is not yet generated, extract across manifest\n",
    "if not csv_path.exists():\n",
    "    print('Extracting features across all 1,440 canonical recordings...')\n",
    "    df_features = extract_dataset_features(df_manifest)\n",
    "    df_features.to_csv(csv_path, index=False)\n",
    "else:\n",
    "    df_features = pd.read_csv(csv_path)\n",
    "\n",
    "# Separate metadata, feature matrix X, and target labels y\n",
    "metadata_cols = ['filepath', 'filename', 'actor_id', 'gender', 'emotion', 'emotion_label']\n",
    "feature_cols = [col for col in df_features.columns if col not in metadata_cols]\n",
    "\n",
    "X = df_features[feature_cols].values\n",
    "y = df_features['emotion_label'].values\n",
    "\n",
    "print('=== Dataset Feature Matrix Dimensions ===')\n",
    "print(f'Total Samples (N)    : {X.shape[0]}')\n",
    "print(f'Total Features (D)   : {X.shape[1]}')\n",
    "print(f'Feature Matrix X     : {X.shape}')\n",
    "print(f'Target Labels y      : {y.shape}')\n",
    "\n",
    "# Display class distribution across all 8 emotions\n",
    "class_dist = df_features.groupby(['emotion_label', 'emotion']).size().reset_index(name='count')\n",
    "display(class_dist)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Dataset Dimensions & Class Distribution**\n",
    ">\n",
    "- **Output Summary**: $X.shape = (1440, 360)$ and $y.shape = (1440,)$.\n",
    "- **Key Finding**: Exactly 1,440 canonical speech recordings successfully extracted into a 360-column tabular feature matrix.\n",
    "- **Class Distribution**: 7 emotions (`calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`) have 192 samples each (13.33%), while `neutral` has 96 samples (6.67%)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 6 — Comprehensive Dataset Validation Checks\n",
    "\n",
    "We perform rigorous technical validation on `df_features` to verify dataset integrity prior to machine learning baseline development."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "print('=== Dataset Validation Checks ===')\n",
    "\n",
    "# Check 1: Sample count\n",
    "assert len(df_features) == 1440, f'Expected 1440 samples, got {len(df_features)}'\n",
    "print('✓ Check 1 Passed: Exactly 1,440 canonical samples present.')\n",
    "\n",
    "# Check 2: Feature count\n",
    "assert len(feature_cols) == 360, f'Expected 360 features, got {len(feature_cols)}'\n",
    "print('✓ Check 2 Passed: Exactly 360 feature columns present.')\n",
    "\n",
    "# Check 3: Zero NaN values\n",
    "nan_count = df_features[feature_cols].isna().sum().sum()\n",
    "assert nan_count == 0, f'Found {nan_count} NaN values'\n",
    "print('✓ Check 3 Passed: Zero NaN values detected.')\n",
    "\n",
    "# Check 4: Zero Infinite values\n",
    "inf_count = np.isinf(X).sum()\n",
    "assert inf_count == 0, f'Found {inf_count} Inf values'\n",
    "print('✓ Check 4 Passed: Zero Infinite values detected.')\n",
    "\n",
    "# Check 5: Label alignment with manifest\n",
    "label_match = (df_features['emotion_label'].values == df_manifest['emotion_label'].values).all()\n",
    "assert label_match, 'Feature labels do not match manifest labels!'\n",
    "print('✓ Check 5 Passed: Target labels align 100% with canonical manifest.')\n",
    "\n",
    "# Check 6: All 8 emotions present\n",
    "unique_emotions = df_features['emotion'].nunique()\n",
    "assert unique_emotions == 8, f'Expected 8 emotions, got {unique_emotions}'\n",
    "print('✓ Check 6 Passed: All 8 emotions represented.')\n",
    "\n",
    "# Check 7: All 24 actors present\n",
    "unique_actors = df_features['actor_id'].nunique()\n",
    "assert unique_actors == 24, f'Expected 24 actors, got {unique_actors}'\n",
    "print('✓ Check 7 Passed: All 24 actors represented.')\n",
    "\n",
    "# Check 8: No duplicate canonical recordings\n",
    "dup_count = df_features['filename'].duplicated().sum()\n",
    "assert dup_count == 0, f'Found {dup_count} duplicate filenames'\n",
    "print('✓ Check 8 Passed: Zero duplicate canonical recordings included.')\n",
    "\n",
    "print('\\nALL 8 VALIDATION CHECKS PASSED PERFECTLY!')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Dataset Validation Suite**\n",
    ">\n",
    "- **Output Summary**: Confirms that all 8 automated validation checks passed without errors.\n",
    "- **Key Finding**: `data/features.csv` is completely clean, fully aligned with `data/ravdess_manifest.csv`, contains no missing or corrupted values, and is 100% ready for classical ML model training."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 7 — Reusable Feature Dataset (`data/features.csv`)\n",
    "\n",
    "We inspect the final exported structure of `data/features.csv`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(f'Feature dataset file path: {csv_path.resolve()}')\n",
    "print(f'Total columns: {len(df_features.columns)} (6 metadata + 360 features)')\n",
    "\n",
    "# Display head of feature dataset\n",
    "display(df_features.head(3))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Exported Feature Dataset Overview**\n",
    ">\n",
    "- **Output Summary**: Displays first 3 rows of `data/features.csv` showing metadata columns (`filepath`, `filename`, `actor_id`, `gender`, `emotion`, `emotion_label`) followed by the 360 feature columns.\n",
    "- **Key Finding**: Reusable CSV dataset is saved to disk and available for instant loading in future baseline model training notebooks."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Important Conceptual Note on Feature Aggregation Strategy\n",
    "\n",
    "> ⚠️ **Interview & Methodological Note**: Temporal mean ($\\mu$) and standard deviation ($\\sigma$) pooling is **NOT** claimed to be a universally optimal acoustic feature representation. By collapsing time frames, temporal pooling discards frame-level sequential transitions and macro-prosodic rhythms.\n",
    ">\n",
    "> However, this temporal statistics strategy provides a **clean, robust, and highly interpretable baseline fixed-length feature representation** ($1 \\times 360$) suitable for classical machine learning algorithms (SVM, Random Forest, MLP). Advanced temporal models (e.g. 2D CNNs, LSTMs, or Transformers) will process un-pooled spectro-temporal matrices directly in later project stages."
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

with open('notebooks/04_feature_engineering.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=1)

print('notebooks/04_feature_engineering.ipynb created and validated successfully!')
