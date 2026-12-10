"""
RAVDESS Dataset Inspection and Exploratory Data Analysis (EDA)
--------------------------------------------------------------
This script inspects the RAVDESS audio dataset located in data/ without
modifying any original data files. It decodes file metadata, calculates
audio properties (sample rate, duration, channels), and outputs dataset
statistics.
"""

import os
import glob
from pathlib import Path
import pandas as pd
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

# Define mappings according to RAVDESS official specification
MODALITY_MAP = {
    '01': 'full-AV',
    '02': 'video-only',
    '03': 'audio-only'
}

CHANNEL_MAP = {
    '01': 'speech',
    '02': 'song'
}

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

INTENSITY_MAP = {
    '01': 'normal',
    '02': 'strong'
}

STATEMENT_MAP = {
    '01': 'Kids are talking by the door',
    '02': 'Dogs are sitting by the door'
}

REPETITION_MAP = {
    '01': '1st repetition',
    '02': '2nd repetition'
}

import wave

def parse_ravdess_filename(filepath):
    """
    Parses a RAVDESS filename format: XX-XX-XX-XX-XX-XX-XX.wav
    Returns a dictionary of decoded metadata fields.
    """
    filename = os.path.basename(filepath)
    name_without_ext = os.path.splitext(filename)[0]
    parts = name_without_ext.split('-')
    
    if len(parts) != 7:
        return None

    modality_code, channel_code, emotion_code, intensity_code, statement_code, repetition_code, actor_code = parts
    
    actor_id = int(actor_code)
    gender = 'male' if actor_id % 2 != 0 else 'female'
    
    return {
        'filepath': str(filepath),
        'filename': filename,
        'modality_code': modality_code,
        'modality': MODALITY_MAP.get(modality_code, 'unknown'),
        'channel_code': channel_code,
        'channel': CHANNEL_MAP.get(channel_code, 'unknown'),
        'emotion_code': emotion_code,
        'emotion': EMOTION_MAP.get(emotion_code, 'unknown'),
        'intensity_code': intensity_code,
        'intensity': INTENSITY_MAP.get(intensity_code, 'unknown'),
        'statement_code': statement_code,
        'statement': STATEMENT_MAP.get(statement_code, 'unknown'),
        'repetition_code': repetition_code,
        'repetition': REPETITION_MAP.get(repetition_code, 'unknown'),
        'actor_code': actor_code,
        'actor_id': actor_id,
        'gender': gender
    }

def inspect_dataset(data_dir='data'):
    """
    Inspects all wav files in data_dir and gathers audio metadata and statistics.
    """
    data_path = Path(data_dir)
    wav_files = list(data_path.glob('**/*.wav'))
    print(f"Total .wav files found on disk: {len(wav_files)}", flush=True)
    
    records = []
    for filepath in wav_files:
        meta = parse_ravdess_filename(filepath)
        if meta is None:
            print(f"Warning: Skipping file with non-standard name: {filepath}", flush=True)
            continue
        
        # Fast Audio properties inspection using wave module
        try:
            with wave.open(str(filepath), 'rb') as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                n_frames = wf.getnframes()
                sampwidth = wf.getsampwidth()
                duration = n_frames / float(sample_rate)
                
            meta['sample_rate'] = sample_rate
            meta['channels'] = channels
            meta['duration'] = duration
            meta['format'] = 'WAV'
            meta['sample_width_bytes'] = sampwidth
            meta['bit_depth'] = sampwidth * 8
            meta['file_size_bytes'] = os.path.getsize(filepath)
            
            # Determine directory source tag
            rel_path = filepath.relative_to(data_path)
            meta['location_tag'] = 'audio_speech_actors_01-24' if 'audio_speech_actors_01-24' in rel_path.parts else 'root_data'
            
            records.append(meta)
        except Exception as e:
            print(f"Error reading audio file {filepath}: {e}", flush=True)
            
    df = pd.DataFrame(records)
    return df

def generate_eda_summary(df):
    """
    Prints summary statistics and checks for dataset balance and integrity.
    """
    print("\n================ DATASET OVERVIEW ================")
    print(f"Total valid audio records parsed: {len(df)}")
    print(f"Directory source breakdown:\n{df['location_tag'].value_counts().to_string()}")
    
    # Filter to unique set (e.g. root_data) to analyze standard single dataset instance
    df_unique = df[df['location_tag'] == 'root_data'].copy() if 'root_data' in df['location_tag'].values else df.copy()
    print(f"\nUnique dataset instance file count: {len(df_unique)}")
    
    print("\n---------------- 1. SPEAKERS / ACTORS ----------------")
    print(f"Number of actors: {df_unique['actor_id'].nunique()}")
    print(f"Actor IDs: {sorted(df_unique['actor_id'].unique())}")
    print(f"Gender breakdown:\n{df_unique['gender'].value_counts().to_string()}")
    print("Files per actor:")
    print(df_unique.groupby('actor_id').size().to_string())

    print("\n---------------- 2. EMOTION DISTRIBUTION ----------------")
    emotion_counts = df_unique['emotion'].value_counts()
    print("Emotion counts and percentages:")
    for emotion, count in emotion_counts.items():
        code = [k for k, v in EMOTION_MAP.items() if v == emotion][0]
        pct = (count / len(df_unique)) * 100
        print(f"  Code {code} | {emotion:<10}: {count} files ({pct:.2f}%)")

    print("\n---------------- 3. EMOTIONAL INTENSITY BREAKDOWN ----------------")
    intensity_df = pd.crosstab(df_unique['emotion'], df_unique['intensity'])
    print(intensity_df.to_string())

    print("\n---------------- 4. AUDIO PROPERTIES ----------------")
    print(f"Sample rates present: {df_unique['sample_rate'].unique()} Hz")
    print(f"Channel counts present: {df_unique['channels'].unique()}")
    print(f"Channel breakdown:\n{df_unique['channels'].value_counts().to_string()}")
    print(f"Bit depths present: {df_unique['bit_depth'].unique()} bit")
    print(f"Audio format: {df_unique['format'].unique()}")
    print(f"Duration Summary (seconds):")
    print(f"  Min duration : {df_unique['duration'].min():.3f} s")
    print(f"  Max duration : {df_unique['duration'].max():.3f} s")
    print(f"  Mean duration: {df_unique['duration'].mean():.3f} s")
    print(f"  Std duration : {df_unique['duration'].std():.3f} s")

    return df_unique

def create_eda_plots(df_unique, output_dir='eda_plots'):
    """
    Generates and saves visual EDA plots for the report.
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # Plot 1: Emotion Distribution
    plt.figure(figsize=(9, 5))
    counts = df_unique['emotion'].value_counts().reindex([EMOTION_MAP[f"{i:02d}"] for i in range(1, 9)])
    bars = plt.bar(counts.index, counts.values, color='#3498db', edgecolor='#2980b9')
    plt.title('RAVDESS Audio Files per Emotion Class', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Emotion', fontsize=12)
    plt.ylabel('Number of Audio Files', fontsize=12)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 2, f'{int(height)}', ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'emotion_distribution.png'), dpi=300)
    plt.close()

    # Plot 2: Audio Duration Distribution
    plt.figure(figsize=(9, 5))
    plt.hist(df_unique['duration'], bins=30, color='#2ecc71', edgecolor='#27ae60')
    plt.title('Audio Duration Distribution across RAVDESS Clips', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Duration (seconds)', fontsize=12)
    plt.ylabel('File Count', fontsize=12)
    plt.axvline(df_unique['duration'].mean(), color='#e74c3c', linestyle='dashed', linewidth=1.5, label=f'Mean ({df_unique["duration"].mean():.2f}s)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'audio_duration_distribution.png'), dpi=300)
    plt.close()

    # Plot 3: Files per Actor by Gender
    plt.figure(figsize=(10, 5))
    actor_counts = df_unique.groupby(['actor_id', 'gender']).size().unstack(fill_value=0)
    actor_counts.plot(kind='bar', stacked=True, color=['#e74c3c', '#3498db'], figsize=(12, 5))
    plt.title('Number of Audio Recordings per Speaker / Actor', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Actor ID (Odd=Male, Even=Female)', fontsize=12)
    plt.ylabel('File Count', fontsize=12)
    plt.legend(title='Gender')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'actor_distribution.png'), dpi=300)
    plt.close()

    print(f"\nEDA plots saved to folder: {output_dir}/")

if __name__ == '__main__':
    df_all = inspect_dataset('data')
    df_unique = generate_eda_summary(df_all)
    create_eda_plots(df_unique)
