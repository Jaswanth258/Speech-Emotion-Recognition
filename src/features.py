"""
Feature extraction module for RAVDESS Speaker Emotion Recognition (SER).

This module extracts fixed-length statistical feature representations (temporal mean and
standard deviation) from Mel-Frequency Cepstral Coefficients (MFCC), Chroma STFT, and
log-power Mel Spectrograms for classical machine learning classifiers (SVM, RF, MLP).
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import librosa

from src.preprocess import preprocess_audio


def extract_mfcc_features(y: np.ndarray, sr: int, n_mfcc: int = 40, n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """
    Extract MFCC features and compute temporal mean and standard deviation.

    Parameters:
        y (np.ndarray): 1D preprocessed audio waveform.
        sr (int): Sampling rate in Hz.
        n_mfcc (int): Number of MFCC coefficients to extract (default: 40).
        n_fft (int): FFT window size (default: 2048).
        hop_length (int): Frame stride in samples (default: 512).

    Returns:
        np.ndarray: 1D vector of length 80 (40 means + 40 stds).
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    mean = np.mean(mfcc, axis=1)
    std = np.std(mfcc, axis=1)
    return np.hstack([mean, std])


def extract_chroma_features(y: np.ndarray, sr: int, n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """
    Extract Chroma STFT features and compute temporal mean and standard deviation.

    Parameters:
        y (np.ndarray): 1D preprocessed audio waveform.
        sr (int): Sampling rate in Hz.
        n_fft (int): FFT window size (default: 2048).
        hop_length (int): Frame stride in samples (default: 512).

    Returns:
        np.ndarray: 1D vector of length 24 (12 means + 12 stds).
    """
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
    mean = np.mean(chroma, axis=1)
    std = np.std(chroma, axis=1)
    return np.hstack([mean, std])


def extract_mel_features(y: np.ndarray, sr: int, n_mels: int = 128, n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """
    Extract Mel Spectrogram features (log-power dB) and compute temporal mean and standard deviation.

    Parameters:
        y (np.ndarray): 1D preprocessed audio waveform.
        sr (int): Sampling rate in Hz.
        n_mels (int): Number of Mel frequency bands (default: 128).
        n_fft (int): FFT window size (default: 2048).
        hop_length (int): Frame stride in samples (default: 512).

    Returns:
        np.ndarray: 1D vector of length 256 (128 means + 128 stds).
    """
    mel_spec_power = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    mel_spec_db = librosa.power_to_db(mel_spec_power, ref=np.max)
    mean = np.mean(mel_spec_db, axis=1)
    std = np.std(mel_spec_db, axis=1)
    return np.hstack([mean, std])


def extract_audio_features(filepath: str | Path, target_sr: int = 22050) -> np.ndarray:
    """
    Load an audio file, apply preprocessing, and extract a combined 360-element feature vector.

    Order of concatenation:
        1. MFCC (80 features: 40 means + 40 stds)
        2. Chroma (24 features: 12 means + 12 stds)
        3. Mel Spectrogram (256 features: 128 means + 128 stds)

    Total: 80 + 24 + 256 = 360 features.

    Parameters:
        filepath (str | Path): Path to the audio file.
        target_sr (int): Target sampling rate for preprocessing (default: 22050).

    Returns:
        np.ndarray: 1D float32 feature array of shape (360,).
    """
    y_proc, sr_proc = preprocess_audio(filepath, target_sr=target_sr, normalize=True)

    mfcc_feats = extract_mfcc_features(y_proc, sr_proc, n_mfcc=40, n_fft=2048, hop_length=512)
    chroma_feats = extract_chroma_features(y_proc, sr_proc, n_fft=2048, hop_length=512)
    mel_feats = extract_mel_features(y_proc, sr_proc, n_mels=128, n_fft=2048, hop_length=512)

    return np.hstack([mfcc_feats, chroma_feats, mel_feats])


def get_feature_names() -> list[str]:
    """
    Generate interpretable column names for the 360 extracted features.

    Returns:
        list[str]: List of 360 feature column names.
    """
    mfcc_names = [f'mfcc_mean_{i+1}' for i in range(40)] + [f'mfcc_std_{i+1}' for i in range(40)]
    chroma_names = [f'chroma_mean_{i+1}' for i in range(12)] + [f'chroma_std_{i+1}' for i in range(12)]
    mel_names = [f'mel_mean_{i+1}' for i in range(128)] + [f'mel_std_{i+1}' for i in range(128)]
    return mfcc_names + chroma_names + mel_names


def extract_dataset_features(manifest_df: pd.DataFrame, target_sr: int = 22050) -> pd.DataFrame:
    """
    Extract 360 features for all recordings in the dataset manifest.

    Parameters:
        manifest_df (pd.DataFrame): RAVDESS dataset manifest DataFrame.
        target_sr (int): Target sampling rate (default: 22050).

    Returns:
        pd.DataFrame: Complete feature dataset containing metadata and 360 feature columns.
    """
    feature_names = get_feature_names()
    records = []

    for idx, row in manifest_df.iterrows():
        filepath = row['filepath']
        # Handle path resolution if called from different working directories
        if not Path(filepath).exists() and Path(f'../{filepath}').exists():
            filepath = f'../{filepath}'

        feats = extract_audio_features(filepath, target_sr=target_sr)

        record = {
            'filepath': row['filepath'],
            'filename': row['filename'],
            'actor_id': row['actor_id'],
            'gender': row['gender'],
            'emotion': row['emotion'],
            'emotion_label': row['emotion_label']
        }
        for name, val in zip(feature_names, feats):
            record[name] = val

        records.append(record)

    return pd.DataFrame(records)


if __name__ == '__main__':
    manifest_path = Path('data/ravdess_manifest.csv')
    if not manifest_path.exists():
        manifest_path = Path('../data/ravdess_manifest.csv')

    print(f'Loading dataset manifest from {manifest_path}...')
    df_manifest = pd.read_csv(manifest_path)
    print(f'Extracting 360 features across {len(df_manifest)} canonical recordings...')

    df_features = extract_dataset_features(df_manifest)

    out_path = Path('data/features.csv')
    df_features.to_csv(out_path, index=False)
    print(f'Successfully saved feature matrix to {out_path}!')
    print(f'Dataset shape: {df_features.shape} (1440 samples x {df_features.shape[1]} columns)')
