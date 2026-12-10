"""
Automated unit tests for src/features.py module.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import unittest

from src.features import (
    extract_mfcc_features,
    extract_chroma_features,
    extract_mel_features,
    extract_audio_features,
    get_feature_names
)
from src.preprocess import preprocess_audio


def get_sample_audio_path():
    filepath = Path('data/Actor_01/03-01-01-01-01-01-01.wav')
    if not filepath.exists() and Path('../data/Actor_01/03-01-01-01-01-01-01.wav').exists():
        filepath = Path('../data/Actor_01/03-01-01-01-01-01-01.wav')
    return filepath


def test_feature_names_length():
    names = get_feature_names()
    assert len(names) == 360
    assert names[0] == 'mfcc_mean_1'
    assert names[39] == 'mfcc_mean_40'
    assert names[40] == 'mfcc_std_1'
    assert names[79] == 'mfcc_std_40'
    assert names[80] == 'chroma_mean_1'
    assert names[103] == 'chroma_std_12'
    assert names[104] == 'mel_mean_1'
    assert names[359] == 'mel_std_128'


def test_mfcc_feature_shape():
    sample_audio_path = get_sample_audio_path()
    y_proc, sr_proc = preprocess_audio(sample_audio_path, target_sr=22050, normalize=True)
    mfcc_feats = extract_mfcc_features(y_proc, sr_proc)
    assert isinstance(mfcc_feats, np.ndarray)
    assert mfcc_feats.shape == (80,)
    assert not np.isnan(mfcc_feats).any()
    assert not np.isinf(mfcc_feats).any()


def test_chroma_feature_shape():
    sample_audio_path = get_sample_audio_path()
    y_proc, sr_proc = preprocess_audio(sample_audio_path, target_sr=22050, normalize=True)
    chroma_feats = extract_chroma_features(y_proc, sr_proc)
    assert isinstance(chroma_feats, np.ndarray)
    assert chroma_feats.shape == (24,)
    assert not np.isnan(chroma_feats).any()
    assert not np.isinf(chroma_feats).any()


def test_mel_feature_shape():
    sample_audio_path = get_sample_audio_path()
    y_proc, sr_proc = preprocess_audio(sample_audio_path, target_sr=22050, normalize=True)
    mel_feats = extract_mel_features(y_proc, sr_proc)
    assert isinstance(mel_feats, np.ndarray)
    assert mel_feats.shape == (256,)
    assert not np.isnan(mel_feats).any()
    assert not np.isinf(mel_feats).any()


def test_combined_audio_features():
    sample_audio_path = get_sample_audio_path()
    combined_feats = extract_audio_features(sample_audio_path, target_sr=22050)
    assert isinstance(combined_feats, np.ndarray)
    assert combined_feats.shape == (360,)
    assert not np.isnan(combined_feats).any()
    assert not np.isinf(combined_feats).any()


if __name__ == '__main__':
    print('Running feature extraction unit tests...')
    test_feature_names_length()
    print('test_feature_names_length PASSED')
    test_mfcc_feature_shape()
    print('test_mfcc_feature_shape PASSED')
    test_chroma_feature_shape()
    print('test_chroma_feature_shape PASSED')
    test_mel_feature_shape()
    print('test_mel_feature_shape PASSED')
    test_combined_audio_features()
    print('test_combined_audio_features PASSED')
    print('All unit tests passed cleanly!')

