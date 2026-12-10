import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from src.preprocess import preprocess_audio

def test_manifest_integrity():
    manifest_path = Path('data/ravdess_manifest.csv')
    assert manifest_path.exists(), "Manifest CSV does not exist!"
    
    df = pd.read_csv(manifest_path)
    print(f"[TEST 1 PASS] Manifest exists. Row count: {len(df)}")
    assert len(df) == 1440, f"Expected 1440 canonical rows, got {len(df)}"
    
    # Check expected columns
    expected_cols = [
        'filepath', 'filename', 'actor_id', 'gender', 'emotion_code',
        'emotion', 'emotion_label', 'intensity_code', 'intensity',
        'statement_code', 'statement', 'repetition_code', 'repetition',
        'sample_rate', 'channels', 'duration', 'bit_depth'
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing expected column: {col}"
    print("[TEST 2 PASS] Manifest column schema verified.")

    # Check emotion labels range 0..7
    unique_labels = sorted(df['emotion_label'].unique())
    assert unique_labels == list(range(8)), f"Expected emotion_labels 0..7, got {unique_labels}"
    print("[TEST 3 PASS] Emotion labels 0..7 verified.")
    
    # Check actor count
    assert df['actor_id'].nunique() == 24, "Expected 24 actors!"
    print("[TEST 4 PASS] 24 unique actors verified.")

def test_audio_preprocessing():
    # Test 1: Standard Mono file
    mono_file = 'data/Actor_01/03-01-01-01-01-01-01.wav'
    y_mono, sr_mono = preprocess_audio(mono_file, target_sr=22050, normalize=True)
    assert sr_mono == 22050
    assert y_mono.ndim == 1
    assert np.max(np.abs(y_mono)) <= 1.0001
    print(f"[TEST 5 PASS] Mono preprocessing succeeded. Shape: {y_mono.shape}, SR: {sr_mono}")

    # Test 2: Stereo file handling (one of the 5 stereo files discovered in EDA)
    stereo_file = 'data/Actor_01/03-01-02-01-01-02-01.wav'
    y_stereo, sr_stereo = preprocess_audio(stereo_file, target_sr=22050, normalize=True)
    assert sr_stereo == 22050
    assert y_stereo.ndim == 1, "Stereo file was not properly converted to 1D mono vector!"
    assert np.max(np.abs(y_stereo)) <= 1.0001
    print(f"[TEST 6 PASS] Stereo preprocessing succeeded. Shape: {y_stereo.shape}, SR: {sr_stereo}")

if __name__ == '__main__':
    print("Running Task 2 verification test suite...")
    test_manifest_integrity()
    test_audio_preprocessing()
    print("\nAll Task 2 Verification Tests Passed Successfully!")
