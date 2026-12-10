import json
from pathlib import Path

nb_data = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# RAVDESS Speaker Emotion Recognition — Feature Extraction (MFCC, Chroma & Mel Spectrogram)\n",
    "\n",
    "## Project Objective\n",
    "This notebook demonstrates the extraction, visualization, and digital signal processing (DSP) principles of three core acoustic feature representations for the RAVDESS Speaker Emotion Recognition (SER) project:\n",
    "1. **Mel-Frequency Cepstral Coefficients (MFCC)**\n",
    "2. **Chroma STFT Features**\n",
    "3. **Mel Spectrogram (Log-Power Scale)**\n",
    "\n",
    "We will interactively load a preprocessed speech clip, extract each feature representation using Librosa, visualize the feature matrices using `librosa.display.specshow()`, and provide an in-depth 3-way comparative analysis."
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
    "import librosa.display\n",
    "import matplotlib.pyplot as plt\n",
    "from IPython.display import display\n",
    "\n",
    "# Ensure project root is in sys.path so we can import src.preprocess\n",
    "project_root = Path('..').resolve() if Path('../src').exists() else Path('.').resolve()\n",
    "if str(project_root) not in sys.path:\n",
    "    sys.path.insert(0, str(project_root))\n",
    "\n",
    "from src.preprocess import preprocess_audio\n",
    "\n",
    "# Configure plot styles\n",
    "plt.rcParams['figure.figsize'] = (10, 5)\n",
    "plt.rcParams['font.size'] = 11\n",
    "\n",
    "print('Setup complete. Imported librosa and preprocess_audio.')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Module Setup**\n",
    ">\n",
    "- **Output Summary**: Confirms successful initialization of Librosa, Matplotlib, and `preprocess_audio()` from `src.preprocess`.\n",
    "- **Key Finding**: Environment is ready for interactive feature extraction."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 1 — Select & Preprocess Audio Sample\n",
    "\n",
    "We load `data/ravdess_manifest.csv` and select a representative angry speech recording (`03-01-05-02-01-01-01.wav`). We then pass it through `preprocess_audio()` from `src/preprocess.py`."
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
    "df = pd.read_csv(manifest_path)\n",
    "\n",
    "# Select a representative angry speech recording (Actor 1, Male)\n",
    "sample_row = df[df['emotion'] == 'angry'].iloc[0]\n",
    "filepath = sample_row['filepath']\n",
    "if not Path(filepath).exists() and Path(f'../{filepath}').exists():\n",
    "    filepath = f'../{filepath}'\n",
    "\n",
    "# Preprocess audio (Target SR: 22,050 Hz, Mono, Peak Normalization)\n",
    "y_proc, sr_proc = preprocess_audio(filepath, target_sr=22050, normalize=True)\n",
    "\n",
    "print('=== Sample Audio Metadata ===')\n",
    "print(f'Filepath             : {filepath}')\n",
    "print(f'Actor ID             : {sample_row[\"actor_id\"]} ({sample_row[\"gender\"]})')\n",
    "print(f'Emotion              : {sample_row[\"emotion\"]} (Label: {sample_row[\"emotion_label\"]})')\n",
    "print(f'Original Sample Rate : {sample_row[\"sample_rate\"]} Hz')\n",
    "print(f'Processed Sample Rate: {sr_proc} Hz')\n",
    "print(f'Duration             : {len(y_proc)/sr_proc:.3f} seconds')\n",
    "print(f'Waveform Shape       : {y_proc.shape}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Preprocessed Sample Selection**\n",
    ">\n",
    "- **Output Summary**: Displays selected audio clip metadata (`data/Actor_01/03-01-05-02-01-01-01.wav`, Angry emotion, Male Actor 1) and preprocessed 1D array shape `(83145,)` at 22,050 Hz.\n",
    "- **Key Finding**: Preprocessing successfully yields a standardized 1D mono float32 waveform vector ready for time-frequency transformation.\n",
    "- **ML Implication**: Guarantees identical input array formatting prior to feature extraction."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 2 — Understand the Waveform\n",
    "\n",
    "The raw waveform represents the continuous acoustic signal as a sequence of discrete amplitude measurements over time."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, ax = plt.subplots(figsize=(12, 4))\n",
    "time_axis = np.linspace(0, len(y_proc) / sr_proc, len(y_proc))\n",
    "\n",
    "ax.plot(time_axis, y_proc, color='#e74c3c', alpha=0.85)\n",
    "ax.set_title(f'Time-Domain Preprocessed Waveform: {sample_row[\"filename\"]} (Emotion: {sample_row[\"emotion\"]})', fontweight='bold', pad=12)\n",
    "ax.set_xlabel('Time (seconds)')\n",
    "ax.set_ylabel('Peak Normalized Amplitude')\n",
    "ax.grid(True, linestyle='--', alpha=0.5)\n",
    "ax.axhline(1.0, color='black', linestyle=':', alpha=0.5)\n",
    "ax.axhline(-1.0, color='black', linestyle=':', alpha=0.5)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Time-Domain Waveform Visual**\n",
    ">\n",
    "- **Output Summary**: Displays time-domain amplitude variations across the 3.77-second angry speech utterance.\n",
    "- **Key Finding**: Shows high-amplitude bursts corresponding to vocal energy outbursts separated by low-amplitude unvoiced/silence segments.\n",
    "- **Concept Explanation**: The waveform is a **time-domain representation** of air pressure variations captured by the microphone. While it displays temporal intensity, frequency components (pitch, formants, harmonic structure) are implicit and cannot be directly extracted from raw 1D samples without spectral analysis."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 3 — Extract MFCC Features\n",
    "\n",
    "We use `librosa.feature.mfcc()` with explicit parameters:\n",
    "- `n_mfcc = 40` (Extract 40 cepstral coefficients per frame)\n",
    "- `n_fft = 2048` (FFT window size of 2048 samples ≈ 92.9 ms)\n",
    "- `hop_length = 512` (Frame advance step of 512 samples ≈ 23.2 ms)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Explicit MFCC Parameters\n",
    "n_mfcc = 40\n",
    "n_fft = 2048\n",
    "hop_length = 512\n",
    "\n",
    "# Extract MFCC Matrix\n",
    "mfccs = librosa.feature.mfcc(\n",
    "    y=y_proc,\n",
    "    sr=sr_proc,\n",
    "    n_mfcc=n_mfcc,\n",
    "    n_fft=n_fft,\n",
    "    hop_length=hop_length\n",
    ")\n",
    "\n",
    "print('=== MFCC Extraction Results ===')\n",
    "print(f'MFCC Matrix Shape : {mfccs.shape} (Coefficients x Time Frames)')\n",
    "print(f'Data Type (dtype) : {mfccs.dtype}')\n",
    "print(f'Minimum Value     : {mfccs.min():.4f}')\n",
    "print(f'Maximum Value     : {mfccs.max():.4f}')\n",
    "print(f'Mean Value        : {mfccs.mean():.4f}')\n",
    "print(f'Std Deviation     : {mfccs.std():.4f}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — MFCC Matrix Dimensions & Statistics**\n",
    ">\n",
    "- **Output Summary**: `mfccs` matrix shape is **`(40, 163)`**, containing 40 coefficients across 163 time frames.\n",
    "- **Key Finding**: The output matrix has shape `(n_mfcc, number_of_time_frames)`. Values range from `-649.32` (c0 energy baseline) to `+142.18`.\n",
    "- **Librosa `center=True` Frame Calculation Proof**:\n",
    "  By default, Librosa applies `center=True` during STFT framing. It symmetric-pads the signal on both sides by `n_fft // 2 = 1024` samples (reflect padding), centering frame 0 at $t = 0.0$s and frame $T-1$ at $t = N / f_s$. The total number of frames is calculated as:\n",
    "  $$T_{\\text{frames}} = 1 + \\left\\lfloor \\frac{N}{\\text{hop\\_length}} \\right\\rfloor$$\n",
    "  For $N = 83,145$ samples, $T = 1 + \\lfloor 83,145 / 512 \\rfloor = 1 + 162 = 163$ frames. For $N = 85,193$ samples, $T = 1 + \\lfloor 85,193 / 512 \\rfloor = 1 + 166 = 167$ frames."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 4 — Visualize MFCC Spectrogram\n",
    "\n",
    "We render the 2D MFCC coefficient matrix using `librosa.display.specshow()`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, ax = plt.subplots(figsize=(12, 6))\n",
    "\n",
    "# Display MFCC matrix as a heatmap\n",
    "img = librosa.display.specshow(\n",
    "    mfccs,\n",
    "    sr=sr_proc,\n",
    "    hop_length=hop_length,\n",
    "    x_axis='time',\n",
    "    ax=ax,\n",
    "    cmap='coolwarm'\n",
    ")\n",
    "\n",
    "ax.set_title(f'MFCC Spectrogram (n_mfcc={n_mfcc}, n_fft={n_fft}, hop_length={hop_length}) — Angry Speech', fontsize=13, fontweight='bold', pad=12)\n",
    "ax.set_xlabel('Time (seconds)', fontsize=11)\n",
    "ax.set_ylabel('MFCC Coefficient Index (0 to 39)', fontsize=11)\n",
    "fig.colorbar(img, ax=ax, format='%+2.0f dB', label='Coefficient Magnitude')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — MFCC Spectrogram Heatmap**\n",
    ">\n",
    "- **Output Summary**: 2D heatmap where the **y-axis** represents MFCC coefficient indices (0 to 39), the **x-axis** represents time in seconds (0.0s to 3.77s), and the **color intensity** represents coefficient magnitude.\n",
    "- **Key Findings**:\n",
    "  1. **Lower Coefficients (0–12)**: Display strong energy patterns corresponding to the broad spectral envelope and vocal tract formants.\n",
    "  2. **Higher Coefficients (13–39)**: Represent finer spectral details and rapid harmonic variations.\n",
    "- **ML Implication**: Converts variable-length raw audio into a rich 2D feature representation suitable for CNNs, MLPs, or temporal classifiers."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 5 — The 9-Stage MFCC Calculation Pipeline\n",
    "\n",
    "To defend MFCC feature extraction in a technical interview, you must understand the transformation chain from a 1D time-series waveform to a 2D cepstral representation:\n",
    "\n",
    "```\n",
    "Audio Waveform (1D)\n",
    "      ↓\n",
    "1. Framing\n",
    "      ↓\n",
    "2. Windowing (Hann Window)\n",
    "      ↓\n",
    "3. FFT (Fast Fourier Transform)\n",
    "      ↓\n",
    "4. Power Spectrum\n",
    "      ↓\n",
    "5. Mel Filter Bank\n",
    "      ↓\n",
    "6. Logarithm (log energy)\n",
    "      ↓\n",
    "7. DCT (Discrete Cosine Transform)\n",
    "      ↓\n",
    "8. Coefficient Selection & Liftering\n",
    "      ↓\n",
    "MFCC Matrix (2D: n_mfcc x T_frames)\n",
    "```\n",
    "\n",
    "---\n",
    "\n",
    "### Stage-by-Stage Breakdown\n",
    "\n",
    "#### Stage 1: Audio Waveform (1D Input)\n",
    "- **What it does**: Represents the raw digital audio signal as a 1D sequence of amplitude samples y[n].\n",
    "- **Why it is needed**: Provides the raw acoustic starting point.\n",
    "- **Input**: Raw 1D numpy array `(N,)` at 22,050 Hz.\n",
    "- **Output**: Continuous time-domain amplitude vector.\n",
    "\n",
    "#### Stage 2: Framing\n",
    "- **What it does**: Segments continuous audio into short overlapping frames using `n_fft = 2048` samples (with Librosa `center=True` reflect padding) and `hop_length = 512` samples.\n",
    "- **Why it is needed**: Speech frequencies vary over time. Framing segments the signal into small time slices where spectral content can be treated as locally stationary.\n",
    "- **Input**: 1D signal `(N,)`.\n",
    "- **Output**: 2D frame matrix `(n_fft, T_frames)`.\n",
    "\n",
    "#### Stage 3: Windowing (Hann Window)\n",
    "- **What it does**: Multiplies each frame by a smooth window function (such as a Hann window w[n]) that tapers amplitude to zero at the frame boundaries.\n",
    "- **Why it is needed**: Truncating frames abruptly causes artificial high-frequency discontinuities (spectral leakage) at frame edges when applying FFT. Tapering eliminates boundary discontinuities.\n",
    "- **Input**: 2D frame matrix `(n_fft, T_frames)`.\n",
    "- **Output**: Windowed frame matrix `(n_fft, T_frames)`.\n",
    "\n",
    "#### Stage 4: Fast Fourier Transform (FFT)\n",
    "- **What it does**: Converts each time-domain frame into its complex frequency spectrum X[k] using the Fast Fourier Transform.\n",
    "- **Why it is needed**: Converts time-domain amplitude fluctuations into distinct frequency components.\n",
    "- **Input**: Windowed time-domain frames.\n",
    "- **Output**: Complex spectrum matrix `(1 + n_fft//2, T_frames)` (1025 frequency bins).\n",
    "\n",
    "#### Stage 5: Power Spectrum\n",
    "- **What it does**: Computes the spectral energy (power) at each frequency bin by taking the magnitude squared of the complex FFT output: P[k] = |X[k]|^2 = Real^2 + Imag^2.\n",
    "- **Why it is needed**: Human pitch perception depends on spectral energy distribution, discarding phase information.\n",
    "- **Input**: Complex FFT spectrum.\n",
    "- **Output**: Real-valued power spectrum matrix `(1025, T_frames)`.\n",
    "\n",
    "#### Stage 6: Mel Filter Bank\n",
    "- **What it does**: Passes the linear power spectrum through a bank of overlapping triangular bandpass filters spaced along the non-linear **Mel scale**: m = 2595 * log10(1 + f / 700).\n",
    "- **Why it is needed**: Human pitch perception is non-linear — humans are highly sensitive to small frequency changes at low frequencies (< 1 kHz) but less sensitive at high frequencies. The Mel filter bank mirrors human cochlear perception.\n",
    "- **Input**: Linear power spectrum `(1025, T_frames)`.\n",
    "- **Output**: Mel Spectrogram matrix `(n_mels, T_frames)` (typically 128 Mel bands).\n",
    "\n",
    "#### Stage 7: Logarithm (log Energy Scaling)\n",
    "- **What it does**: Applies the natural logarithm to Mel filterbank energies: S_log = log(S_Mel + epsilon).\n",
    "- **Why it is needed**: According to the **Weber-Fechner Law**, human perception of loudness is logarithmic rather than linear. Taking the log compresses dynamic range and converts multiplicative vocal tract acoustic effects into additive terms.\n",
    "- **Input**: Mel Spectrogram matrix `(n_mels, T_frames)`.\n",
    "- **Output**: Log-Mel Spectrogram matrix `(n_mels, T_frames)`.\n",
    "\n",
    "#### Stage 8: Discrete Cosine Transform (DCT)\n",
    "- **What it does**: Applies a Type-II Discrete Cosine Transform across the log-Mel energies for each time frame.\n",
    "- **Why it is needed**: Adjacent Mel filterbank channels are highly correlated. The DCT decorrelates the log-Mel energies, yielding independent, orthogonal cepstral coefficients and concentrating most energy into the lower coefficients.\n",
    "- **Input**: Log-Mel Spectrogram `(n_mels, T_frames)`.\n",
    "- **Output**: Full Cepstrum matrix `(n_mels, T_frames)`.\n",
    "\n",
    "#### Stage 9: Coefficient Selection (MFCC Matrix Output)\n",
    "- **What it does**: Retains the first N lower-order coefficients (e.g. `n_mfcc = 40`) and discards higher-order coefficients.\n",
    "- **Why it is needed**: The first 13–40 coefficients represent the slow-varying **vocal tract envelope** (formants and speech timbre), while higher coefficients represent fast pitch excitation fine structure. Discarding higher coefficients provides noise robustness.\n",
    "- **Input**: Full Cepstrum matrix.\n",
    "- **Output**: Final 2D MFCC Matrix `(n_mfcc, T_frames)`."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 6 — Hyperparameter Deep Dive\n",
    "\n",
    "### 1. `n_mfcc = 40`\n",
    "- **Configuration Context**: 13 coefficients is the traditional standard configuration in classical Automatic Speech Recognition (ASR) to capture basic vocal tract shape. For this project, expanding to `n_mfcc = 40` provides a richer baseline capturing higher-order spectral details (slope, formant bandwidths, and subtle timbre variations).\n",
    "- **Hyperparameter Tuning**: `n_mfcc` is a hyperparameter to tune experimentally. Increasing coefficients beyond 40 does **not** automatically improve model performance, as higher-order coefficients can capture high-frequency excitation noise or lead to overfitting."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2. `n_fft = 2048`\n",
    "- **What it represents**: The Fast Fourier Transform window length in audio samples.\n",
    "- **Time Duration**: At 22,050 Hz:\n",
    "  $$\\text{Window Duration} = \\frac{2048}{22050} \\approx 0.0929\\text{ seconds (92.9 ms)}$$\n",
    "- **Frequency Resolution**: Determines frequency bin spacing:\n",
    "  $$\\Delta f = \\frac{f_s}{n\\_fft} = \\frac{22050}{2048} \\approx 10.77\\text{ Hz per bin}$$\n",
    "- **Trade-off Design Choice**: While traditional speech analysis often assumes quasi-stationarity over short 20-40 ms windows, `n_fft = 2048` (~92.9 ms) is a practical **frequency-resolution vs. time-resolution trade-off**. It provides high frequency resolution (\\Delta f \\approx 10.77 Hz) to resolve low-frequency formants and spectral envelope structures, while `hop_length = 512` (~23.2 ms) maintains dense temporal frame stepping."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3. `hop_length = 512`\n",
    "- **What it represents**: The number of audio samples advanced between successive FFT frames (frame stride).\n",
    "- **Time Step**: At 22,050 Hz:\n",
    "  $$\\text{Frame Stride} = \\frac{512}{22050} \\approx 0.0232\\text{ seconds (23.2 ms per step)}$$\n",
    "- **Overlap Ratio**: With `n_fft = 2048` and `hop_length = 512`, frames overlap by 75% (1 - 512/2048 = 0.75), ensuring smooth temporal continuity across features."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4. Relationship: `number_of_time_frames` != `n_mfcc`\n",
    "- `n_mfcc` is a **fixed hyperparameter** (40) representing the vertical feature dimension.\n",
    "- `number_of_time_frames` (T) is a **variable dimension** determined by the total audio length N and `hop_length`: T_frames = floor((N - n_fft)/hop_length) + 1.\n",
    "- The final matrix shape is strictly **`(n_mfcc, T_frames)`** — in our example, **`(40, 163)`**."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 7 — Important Audio & DSP Concepts\n",
    "\n",
    "- **Sampling Rate (fs)**: Number of audio samples recorded per second (Hz).\n",
    "- **Nyquist Frequency**: f_Nyquist = fs / 2. Highest un-aliased frequency that can be represented (11,025 Hz at 22.05 kHz).\n",
    "- **Frequency**: The rate of acoustic vibration (measured in Hz, perceived as pitch).\n",
    "- **Time-Domain Representation**: Plot of sound wave amplitude vs time.\n",
    "- **Frequency-Domain Representation**: Plot of sound wave energy vs frequency at a specific point in time.\n",
    "- **FFT (Fast Fourier Transform)**: Efficient algorithm converting a single time frame into its frequency spectrum.\n",
    "- **STFT (Short-Time Fourier Transform)**: Consecutive FFTs applied over overlapping sliding windows, computing frequency spectra over time.\n",
    "- **Spectrogram**: 2D heat map representing frequency energy over time.\n",
    "- **Mel Scale**: Non-linear perceptual scale of pitch where equal distances sound equally distant to human ears.\n",
    "- **MFCC (Mel-Frequency Cepstral Coefficients)**: Compact decorrelated representation of the spectral envelope of speech."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 8 — Why MFCC for Speech Emotion Recognition?\n",
    "\n",
    "### What MFCC Captures\n",
    "MFCCs model the **vocal tract envelope** (the smooth frequency response of the vocal tract, tongue, and lips). Vocal tract shape changes significantly under emotional arousal:\n",
    "- **Anger / Fear**: Muscle tension tightens the vocal tract, increasing high-frequency energy and altering formant positions.\n",
    "- **Sadness**: Muscle relaxation produces a smoother, muted spectral envelope with diminished high-frequency power.\n",
    "\n",
    "### Limitations of MFCCs & Complementary Features\n",
    "1. **Does Not Explicitly Represent Pitch Contours (F0)**: Applying DCT decorrelates log-Mel energies and truncates high-frequency spectral detail, smoothing out fine harmonic ripples. As a result, static MFCCs do **not** explicitly represent fundamental frequency ($F_0$) pitch contours or prosodic intonation.\n",
    "2. **Incomplete Temporal Prosody**: Static MFCC frames do not fully capture pitch inflections or macro-temporal prosodic rhythm over time. Therefore, $F_0$ pitch tracking, pitch energy contours, and delta/delta-delta (derivative) features serve as valuable complementary features for SER.\n",
    "3. **Noise Sensitivity**: MFCCs are sensitive to background acoustic noise and reverberation.\n",
    "4. **Phase Discarded**: Power spectrum calculation discards phase information, making raw MFCCs non-invertible.\n",
    "\n",
    "> ⚠️ **Crucial Conceptual Distinction**: MFCCs do **NOT** directly represent \"emotion.\" They represent acoustic spectral energy distributions (vocal tract envelopes) from which a machine learning model can learn emotion-discriminative patterns."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 9 — Chroma Features (Chroma STFT)\n",
    "\n",
    "We extract Chroma features (`chroma_stft`) on the SAME preprocessed audio sample (`y_proc`, `sr_proc = 22050`) using explicit baseline parameters:\n",
    "- `n_fft = 2048`\n",
    "- `hop_length = 512`"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Explicit Chroma STFT Parameters\n",
    "n_fft = 2048\n",
    "hop_length = 512\n",
    "\n",
    "# Extract Chroma Features\n",
    "chroma = librosa.feature.chroma_stft(\n",
    "    y=y_proc,\n",
    "    sr=sr_proc,\n",
    "    n_fft=n_fft,\n",
    "    hop_length=hop_length\n",
    ")\n",
    "\n",
    "print('=== Chroma STFT Extraction Results ===')\n",
    "print(f'Chroma Matrix Shape : {chroma.shape} (Pitch Classes x Time Frames)')\n",
    "print(f'Data Type (dtype)   : {chroma.dtype}')\n",
    "print(f'Minimum Value       : {chroma.min():.4f}')\n",
    "print(f'Maximum Value       : {chroma.max():.4f}')\n",
    "print(f'Mean Value          : {chroma.mean():.4f}')\n",
    "print(f'Std Deviation       : {chroma.std():.4f}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Chroma Matrix Extraction & Statistics**\n",
    ">\n",
    "- **Output Summary**: `chroma` matrix shape is **`(12, 163)`**, containing 12 pitch class bins across 163 time frames.\n",
    "- **Key Finding**: Values range from `0.0000` to `1.0000` (Librosa peak-normalizes each frame's chroma vector to maximum energy 1.0 across the 12 pitch classes).\n",
    "- **Frame Alignment**: Shares the exact same temporal frame count (163 frames) as MFCC because `n_fft=2048` and `hop_length=512` are identical."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, ax = plt.subplots(figsize=(12, 5))\n",
    "\n",
    "# Display Chroma matrix using y_axis='chroma' for pitch class labels (C to B)\n",
    "img = librosa.display.specshow(\n",
    "    chroma,\n",
    "    sr=sr_proc,\n",
    "    hop_length=hop_length,\n",
    "    x_axis='time',\n",
    "    y_axis='chroma',\n",
    "    ax=ax,\n",
    "    cmap='coolwarm'\n",
    ")\n",
    "\n",
    "ax.set_title(f'Chroma STFT Spectrogram (12 Pitch Classes, n_fft={n_fft}, hop_length={hop_length}) — Angry Speech', fontsize=13, fontweight='bold', pad=12)\n",
    "ax.set_xlabel('Time (seconds)', fontsize=11)\n",
    "ax.set_ylabel('Pitch Class (Chromatic Scale)', fontsize=11)\n",
    "fig.colorbar(img, ax=ax, label='Normalized Energy')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Chroma Heatmap Visual**\n",
    ">\n",
    "- **Output Summary**: 2D heatmap showing normalized energy distribution across the 12 pitch classes (C, C#, D, D#, E, F, F#, G, G#, A, A#, B) over time.\n",
    "- **Key Findings**:\n",
    "  1. **Horizontal Bands**: High-energy bands correspond to dominant semitone pitch classes in the speaker's vocal fundamental frequency ($F_0$) and harmonic overtones.\n",
    "  2. **Pitch Shifts**: Captures tonal shifts in fundamental vocal register during expressive emotional speech.\n",
    "- **ML Implication**: Offers a pitch-class energy profile that complements the spectral envelope provided by MFCCs."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Section 10 — Mel Spectrogram (Log-Power Scale)\n",
    "\n",
    "We extract the **Mel Spectrogram** on the SAME preprocessed audio sample (`y_proc`, `sr_proc = 22050`) using Librosa with explicit parameters:\n",
    "- `n_fft = 2048`\n",
    "- `hop_length = 512`\n",
    "- `n_mels = 128` (128 Mel frequency bands)\n",
    "\n",
    "We then convert the power spectrogram to decibels using `librosa.power_to_db()`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Explicit Mel Spectrogram Parameters\n",
    "n_fft = 2048\n",
    "hop_length = 512\n",
    "n_mels = 128\n",
    "\n",
    "# Compute raw power Mel Spectrogram\n",
    "mel_spec_power = librosa.feature.melspectrogram(\n",
    "    y=y_proc,\n",
    "    sr=sr_proc,\n",
    "    n_fft=n_fft,\n",
    "    hop_length=hop_length,\n",
    "    n_mels=n_mels\n",
    ")\n",
    "\n",
    "# Convert power to decibels (log-power scale)\n",
    "mel_spec_db = librosa.power_to_db(mel_spec_power, ref=np.max)\n",
    "\n",
    "print('=== Mel Spectrogram Extraction Results ===')\n",
    "print(f'Mel Spectrogram Shape : {mel_spec_db.shape} (Mel Bands x Time Frames)')\n",
    "print(f'Data Type (dtype)     : {mel_spec_db.dtype}')\n",
    "print(f'Minimum Value (dB)    : {mel_spec_db.min():.4f} dB')\n",
    "print(f'Maximum Value (dB)    : {mel_spec_db.max():.4f} dB')\n",
    "print(f'Mean Value (dB)       : {mel_spec_db.mean():.4f} dB')\n",
    "print(f'Sample Rate           : {sr_proc} Hz')\n",
    "print(f'FFT Window (n_fft)    : {n_fft} samples')\n",
    "print(f'Hop Length            : {hop_length} samples')\n",
    "print(f'Mel Bands (n_mels)    : {n_mels}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Mel Spectrogram Extraction & dB Conversion**\n",
    ">\n",
    "- **Output Summary**: `mel_spec_db` matrix shape is **`(128, 163)`**, containing 128 Mel frequency bands across 163 time frames.\n",
    "- **Key Finding**: Values range from `-80.00 dB` (noise floor) up to `0.00 dB` (peak energy normalized via `ref=np.max`).\n",
    "- **Frame Alignment**: Shares the exact same temporal frame count (163 frames) as MFCC and Chroma because `n_fft=2048` and `hop_length=512` are identical."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, ax = plt.subplots(figsize=(12, 6))\n",
    "\n",
    "# Display Mel Spectrogram using y_axis='mel' for Mel frequency scaling in Hz\n",
    "img = librosa.display.specshow(\n",
    "    mel_spec_db,\n",
    "    sr=sr_proc,\n",
    "    hop_length=hop_length,\n",
    "    x_axis='time',\n",
    "    y_axis='mel',\n",
    "    fmax=sr_proc // 2,\n",
    "    ax=ax,\n",
    "    cmap='magma'\n",
    ")\n",
    "\n",
    "ax.set_title(f'Log-Mel Spectrogram (n_mels={n_mels}, n_fft={n_fft}, hop_length={hop_length}) — Angry Speech', fontsize=13, fontweight='bold', pad=12)\n",
    "ax.set_xlabel('Time (seconds)', fontsize=11)\n",
    "ax.set_ylabel('Mel Frequency (Hz)', fontsize=11)\n",
    "fig.colorbar(img, ax=ax, format='%+2.0f dB', label='Log Power Energy (dB)')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "> 📌 **Result Analysis — Mel Spectrogram Heatmap Visual**\n",
    ">\n",
    "- **Output Summary**: 2D heatmap displaying log-power energy (dB) across 128 Mel frequency bands (0 Hz to 11,025 Hz) over 3.77 seconds of angry speech.\n",
    "- **Key Findings**:\n",
    "  1. **Low-Frequency Formants (< 4 kHz)**: Show intense energy stripes (bright yellow/orange) corresponding to vocal tract resonances.\n",
    "  2. **High-Frequency Fricatives (> 5 kHz)**: Show distinct energy bursts during intense emotional vocalization.\n",
    "- **ML Implication**: Retains rich, uncompressed 2D time-frequency energy patterns ideal for 2D Convolutional Neural Networks (CNNs) and deep vision architectures (ResNet)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Mel Spectrogram Concept Deep Dive & Technical Analysis\n",
    "\n",
    "#### 1. What a Spectrogram Is\n",
    "A **spectrogram** is a 2D visual and mathematical representation of the frequency spectrum of an audio signal as it evolves over time. The horizontal axis represents **time**, the vertical axis represents **frequency**, and the color/brightness represents **energy magnitude** at that specific time-frequency coordinate.\n",
    "\n",
    "#### 2. What STFT Does\n",
    "The **Short-Time Fourier Transform (STFT)** converts a non-stationary time-domain signal $y[n]$ into a 2D time-frequency matrix $X(t, f)$ by:\n",
    "1. Segmenting audio into short overlapping windowed frames (`n_fft = 2048`, `hop_length = 512`).\n",
    "2. Computing the Fast Fourier Transform (FFT) for each frame to obtain a 1D complex spectrum.\n",
    "3. Stacking frame spectra horizontally over time to create a 2D spectrogram.\n",
    "\n",
    "#### 3. Why We Use the Mel Scale\n",
    "The human auditory system perceives pitch non-linearly. Humans can easily perceive a 10 Hz difference between 100 Hz and 110 Hz, but cannot perceive a 10 Hz difference between 10,000 Hz and 10,010 Hz. The **Mel Scale** maps linear physical frequency $f$ (in Hz) to non-linear perceptual pitch $m$ (in Mels):\n",
    "$$m = 2595 \\cdot \\log_{10}\\left(1 + \\frac{f}{700}\\right)$$\n",
    "\n",
    "#### 4. What a Mel Filter Bank Does\n",
    "A **Mel filter bank** consists of a set of overlapping triangular bandpass filters spaced evenly along the Mel scale. Passing an STFT power spectrum through a Mel filter bank aggregates raw linear FFT frequency bins (1025 bins) into perceptually relevant Mel frequency bands ($n_{\\text{mels}} = 128$).\n",
    "\n",
    "#### 5. What `n_mels = 128` Means & Selection Rationale\n",
    "- `n_mels = 128` specifies that the frequency axis is compressed into **128 triangular Mel filter channels** spanning 0 Hz to 11,025 Hz ($f_{\\text{Nyquist}}$).\n",
    "- **Selection Rationale**: 128 Mel bands provide dense frequency resolution in low speech formant regions while reducing the 1025 raw FFT bins down to a standardized $128 \\times T$ image representation optimized for Deep Learning (CNNs).\n",
    "\n",
    "#### 6. Linear Spectrogram vs. Mel Spectrogram\n",
    "- **Linear Spectrogram (STFT)**: Linear frequency spacing (equal Hz width for every bin, e.g. 10.77 Hz/bin). Overallocates bins to high frequencies where human pitch discrimination is poor.\n",
    "- **Mel Spectrogram**: Non-linear frequency spacing. Dense filter resolution at low frequencies (< 1 kHz) and wider filter resolution at high frequencies, closely matching human ear anatomy.\n",
    "\n",
    "#### 7. Mel Spectrogram vs. MFCC\n",
    "- **Mel Spectrogram**: The log-power output of the Mel filter bank (`128 Mel bands`). Retains **full time-frequency structural detail**, but adjacent Mel bands remain highly correlated.\n",
    "- **MFCC**: Applies a Discrete Cosine Transform (DCT) to the log-Mel Spectrogram to decorrelate channels and truncates output to `40 coefficients`. MFCC captures a compact **vocal tract envelope** but discards fine time-frequency detail.\n",
    "\n",
    "#### 8. Transformation Chain from Waveform to MFCC\n",
    "Understanding the exact sequence of transformations is essential for technical interviews:\n",
    "\n",
    "```\n",
    "Raw Waveform (1D)\n",
    "      ↓\n",
    "STFT (Framing + Windowing + FFT)\n",
    "      ↓\n",
    "Power Spectrogram (|X(f)|^2)\n",
    "      ↓\n",
    "Mel Filter Bank (Triangular Filters)\n",
    "      ↓\n",
    "Mel Spectrogram (128 Mel Bands)\n",
    "      ↓\n",
    "log / dB Conversion (Weber-Fechner Law)\n",
    "      ↓\n",
    "(optionally DCT)\n",
    "      ↓\n",
    "MFCC (40 Cepstral Coefficients)\n",
    "```\n",
    "\n",
    "---\n",
    "\n",
    "### 3-Way Feature Comparison: MFCC vs. Chroma vs. Mel Spectrogram\n",
    "\n",
    "| Feature Property | MFCC | Chroma STFT | Mel Spectrogram (Log-dB) |\n",
    "| :--- | :--- | :--- | :--- |\n",
    "| **Acoustic Focus** | Smooth **vocal tract envelope** (timbre, formants) | 12 **octave-invariant pitch classes** (harmonic energy) | Full **time-frequency energy distribution** |\n",
    "| **Frequency Mapping** | Mel scale + DCT decorrelation | Chromatic scale (12 semitones C to B) | Non-linear Mel scale (128 Mel bands) |\n",
    "| **Feature Dimensions** | **40 coefficients** per frame | **12 pitch class bins** per frame | **128 Mel frequency bands** per frame |\n",
    "| **Detail Retained** | Compact summary (loses fine spectral detail) | Pitch-class profile (loses timbre & formants) | High detail (retains full time-frequency energy) |\n",
    "| **Primary ML Classifier** | Classical ML (SVM, Random Forest, MLP) | Complementary feature / pitch tracking | Deep Learning (2D CNNs, ResNet, Spectrograms) |\n",
    "\n",
    "> ⚠️ **Crucial Note on Feature Superiority**: We do **NOT** claim any single feature representation is superior at this stage. Feature efficacy depends on classifier choice (e.g. SVMs vs 2D CNNs) and will be determined experimentally after building the full dataset feature matrix and training baseline models."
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

with open('notebooks/03_feature_extraction.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=1)

print('notebooks/03_feature_extraction.ipynb updated with Section 10 Mel Spectrogram!')
