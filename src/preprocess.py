"""
Audio Preprocessing Module for RAVDESS Speaker Emotion Recognition
-------------------------------------------------------------------
This module defines the justified, standardized audio preprocessing pipeline:
1. Audio loading
2. Stereo-to-mono conversion (channel averaging)
3. Sample rate resampling (default: 22,050 Hz)
4. Peak amplitude normalization (scaling to [-1.0, +1.0])
"""

import numpy as np
import librosa
import soundfile as sf

def preprocess_audio(filepath, target_sr=22050, normalize=True):
    """
    Loads an audio file, converts stereo to mono if needed, resamples to target_sr,
    and applies peak amplitude normalization.

    Parameters:
        filepath (str or Path): Path to the WAV audio file.
        target_sr (int): Target sampling rate in Hz (default: 22050 Hz).
        normalize (bool): Whether to peak-normalize amplitude to [-1.0, 1.0].

    Returns:
        tuple: (waveform: np.ndarray 1D float32, sample_rate: int)
    """
    # Step 1 & 2: Load audio with librosa. mono=True automatically averages stereo channels
    # To demonstrate explicit channel handling for interview settings:
    waveform, sr = librosa.load(filepath, sr=None, mono=False)
    
    # Handle stereo vs mono explicitly
    if waveform.ndim > 1:
        # Convert multi-channel (stereo) to mono by averaging channels along axis 0
        waveform = np.mean(waveform, axis=0)
        
    # Step 3: Resample to target_sr if original sample rate differs
    if sr != target_sr:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Step 4: Peak Amplitude Normalization
    if normalize:
        max_val = np.max(np.abs(waveform))
        if max_val > 0:
            waveform = waveform / max_val

    # Ensure float32 1D numpy array
    waveform = waveform.astype(np.float32)
    return waveform, sr

if __name__ == '__main__':
    # Simple self-test demo
    import sys
    test_file = 'data/Actor_01/03-01-01-01-01-01-01.wav'
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
    
    y, sr = preprocess_audio(test_file, target_sr=22050, normalize=True)
    print(f"Preprocessed {test_file}:")
    print(f"  Output shape: {y.shape}")
    print(f"  Sample rate: {sr} Hz")
    print(f"  Min amplitude: {np.min(y):.4f}")
    print(f"  Max amplitude: {np.max(y):.4f}")
