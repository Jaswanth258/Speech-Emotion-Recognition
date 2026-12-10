"""
RAVDESS Data Loader and Manifest Generator
-------------------------------------------
This script scans the RAVDESS dataset in data/, excludes duplicate directory
trees, constructs a clean metadata DataFrame with 0-indexed ML emotion labels,
and saves the canonical manifest to data/ravdess_manifest.csv.
"""

import os
from pathlib import Path
import pandas as pd
import wave

# Define RAVDESS mappings
MODALITY_MAP = {'01': 'full-AV', '02': 'video-only', '03': 'audio-only'}
CHANNEL_MAP = {'01': 'speech', '02': 'song'}
EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# 0-indexed numeric label encoding suitable for machine learning (0 to 7)
EMOTION_LABEL_ENCODING = {
    'neutral': 0,
    'calm': 1,
    'happy': 2,
    'sad': 3,
    'angry': 4,
    'fearful': 5,
    'disgust': 6,
    'surprised': 7
}

INTENSITY_MAP = {'01': 'normal', '02': 'strong'}
STATEMENT_MAP = {
    '01': 'Kids are talking by the door',
    '02': 'Dogs are sitting by the door'
}
REPETITION_MAP = {'01': '1st repetition', '02': '2nd repetition'}

def parse_ravdess_filename(filepath):
    """
    Parses a RAVDESS filename format: XX-XX-XX-XX-XX-XX-XX.wav
    Returns metadata dict or None if invalid.
    """
    filename = os.path.basename(filepath)
    name_without_ext = os.path.splitext(filename)[0]
    parts = name_without_ext.split('-')
    
    if len(parts) != 7:
        return None

    modality_code, channel_code, emotion_code, intensity_code, statement_code, repetition_code, actor_code = parts
    
    actor_id = int(actor_code)
    gender = 'male' if actor_id % 2 != 0 else 'female'
    emotion_name = EMOTION_MAP.get(emotion_code, 'unknown')
    emotion_label = EMOTION_LABEL_ENCODING.get(emotion_name, -1)
    
    return {
        'filepath': str(filepath).replace('\\', '/'),
        'filename': filename,
        'actor_id': actor_id,
        'gender': gender,
        'emotion_code': emotion_code,
        'emotion': emotion_name,
        'emotion_label': emotion_label,
        'intensity_code': intensity_code,
        'intensity': INTENSITY_MAP.get(intensity_code, 'unknown'),
        'statement_code': statement_code,
        'statement': STATEMENT_MAP.get(statement_code, 'unknown'),
        'repetition_code': repetition_code,
        'repetition': REPETITION_MAP.get(repetition_code, 'unknown')
    }

def create_manifest(data_dir='data', output_csv='data/ravdess_manifest.csv'):
    """
    Scans canonical RAVDESS files (filtering out duplicate directory wrapper),
    extracts audio header attributes, builds a clean DataFrame, and saves CSV.
    """
    data_path = Path(data_dir)
    # Target only canonical top-level Actor_* folders directly under data/
    wav_files = []
    for actor_dir in sorted(data_path.glob('Actor_*')):
        if actor_dir.is_dir():
            wav_files.extend(sorted(actor_dir.glob('*.wav')))
            
    print(f"Scanning canonical RAVDESS dataset... Found {len(wav_files)} files in top-level Actor folders.")
    
    records = []
    for filepath in wav_files:
        meta = parse_ravdess_filename(filepath)
        if meta is None:
            continue
        
        # Extract audio metadata
        try:
            with wave.open(str(filepath), 'rb') as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                n_frames = wf.getnframes()
                sampwidth = wf.getsampwidth()
                duration = n_frames / float(sample_rate)
                
            meta['sample_rate'] = sample_rate
            meta['channels'] = channels
            meta['duration'] = round(duration, 4)
            meta['bit_depth'] = sampwidth * 8
            
            records.append(meta)
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            
    df = pd.DataFrame(records)
    
    # Reorder columns to standard schema
    columns_order = [
        'filepath', 'filename', 'actor_id', 'gender', 'emotion_code',
        'emotion', 'emotion_label', 'intensity_code', 'intensity',
        'statement_code', 'statement', 'repetition_code', 'repetition',
        'sample_rate', 'channels', 'duration', 'bit_depth'
    ]
    df = df[columns_order]
    
    # Ensure directory exists and save CSV
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Manifest successfully saved to {output_csv} with {len(df)} canonical records.")
    return df

if __name__ == '__main__':
    create_manifest()
