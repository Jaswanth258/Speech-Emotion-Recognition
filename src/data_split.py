"""
Speaker-independent data splitting module for RAVDESS Speaker Emotion Recognition (SER).

This module performs strict actor-level dataset splitting to guarantee zero speaker leakage
between training, validation, and testing sets.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd


def get_speaker_split(
    features_df: pd.DataFrame = None,
    csv_path: str | Path = 'data/features.csv',
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset into speaker-independent train (66.67%), validation (16.67%), and test (16.67%) sets.

    Allocation:
        - Total Actors: 24 (12 Male, 12 Female)
        - Train: 16 actors (8 Male, 8 Female) -> 960 recordings (66.67%)
        - Validation: 4 actors (2 Male, 2 Female) -> 240 recordings (16.67%)
        - Test: 4 actors (2 Male, 2 Female) -> 240 recordings (16.67%)

    Parameters:
        features_df (pd.DataFrame, optional): Loaded features DataFrame. If None, loads from csv_path.
        csv_path (str | Path): Path to features CSV file (default: 'data/features.csv').
        random_state (int): Random seed for reproducible actor selection (default: 42).

    Returns:
        tuple containing:
            - train_df (pd.DataFrame)
            - val_df (pd.DataFrame)
            - test_df (pd.DataFrame)
            - X_train (np.ndarray): Shape (960, 360)
            - X_val (np.ndarray): Shape (240, 360)
            - X_test (np.ndarray): Shape (240, 360)
            - y_train (np.ndarray): Shape (960,)
            - y_val (np.ndarray): Shape (240,)
            - y_test (np.ndarray): Shape (240,)
    """
    if features_df is None:
        csv_p = Path(csv_path)
        if not csv_p.exists() and Path(f'../{csv_path}').exists():
            csv_p = Path(f'../{csv_path}')
        features_df = pd.read_csv(csv_p)

    # Separate male (odd actor_id) and female (even actor_id) actors
    unique_actors = sorted(features_df['actor_id'].unique())
    male_actors = np.array([a for a in unique_actors if a % 2 == 1])
    female_actors = np.array([a for a in unique_actors if a % 2 == 0])

    # Shuffle actors reproducibly
    rng = np.random.default_rng(random_state)
    shuffled_males = rng.permutation(male_actors)
    shuffled_females = rng.permutation(female_actors)

    # Gender-stratified allocation:
    # Train: 8 Males + 8 Females = 16 Actors (960 recordings)
    # Val  : 2 Males + 2 Females = 4 Actors (240 recordings)
    # Test : 2 Males + 2 Females = 4 Actors (240 recordings)
    train_actors = sorted(list(shuffled_males[:8]) + list(shuffled_females[:8]))
    val_actors = sorted(list(shuffled_males[8:10]) + list(shuffled_females[8:10]))
    test_actors = sorted(list(shuffled_males[10:]) + list(shuffled_females[10:]))

    train_df = features_df[features_df['actor_id'].isin(train_actors)].reset_index(drop=True)
    val_df = features_df[features_df['actor_id'].isin(val_actors)].reset_index(drop=True)
    test_df = features_df[features_df['actor_id'].isin(test_actors)].reset_index(drop=True)

    metadata_cols = ['filepath', 'filename', 'actor_id', 'gender', 'emotion', 'emotion_label']
    feature_cols = [c for c in features_df.columns if c not in metadata_cols]

    X_train = train_df[feature_cols].values
    X_val = val_df[feature_cols].values
    X_test = test_df[feature_cols].values

    y_train = train_df['emotion_label'].values
    y_val = val_df['emotion_label'].values
    y_test = test_df['emotion_label'].values

    return train_df, val_df, test_df, X_train, X_val, X_test, y_train, y_val, y_test


def verify_speaker_split(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> bool:
    """
    Run technical validation checks to verify speaker independence and sample accounting.

    Parameters:
        train_df (pd.DataFrame): Training set DataFrame.
        val_df (pd.DataFrame): Validation set DataFrame.
        test_df (pd.DataFrame): Test set DataFrame.

    Returns:
        bool: True if all checks pass.
    """
    train_actors = set(train_df['actor_id'].unique())
    val_actors = set(val_df['actor_id'].unique())
    test_actors = set(test_df['actor_id'].unique())

    # Check 1: Zero actor overlap
    assert len(train_actors.intersection(val_actors)) == 0, 'Train and Val actors overlap!'
    assert len(train_actors.intersection(test_actors)) == 0, 'Train and Test actors overlap!'
    assert len(val_actors.intersection(test_actors)) == 0, 'Val and Test actors overlap!'

    # Check 2: Zero filepath overlap
    train_files = set(train_df['filepath'])
    val_files = set(val_df['filepath'])
    test_files = set(test_df['filepath'])
    assert len(train_files.intersection(val_files)) == 0, 'Train and Val filepaths overlap!'
    assert len(train_files.intersection(test_files)) == 0, 'Train and Test filepaths overlap!'
    assert len(val_files.intersection(test_files)) == 0, 'Val and Test filepaths overlap!'

    # Check 3: Total sample accounting
    total_samples = len(train_df) + len(val_df) + len(test_df)
    assert total_samples == 1440, f'Expected 1440 total samples, got {total_samples}'

    # Check 4: Actor count accounting
    total_actors = len(train_actors) + len(val_actors) + len(test_actors)
    assert total_actors == 24, f'Expected 24 total actors, got {total_actors}'

    return True


if __name__ == '__main__':
    print('Executing speaker-independent dataset split...')
    train_df, val_df, test_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    verify_speaker_split(train_df, val_df, test_df)

    print('=== Speaker Split Verification Results ===')
    print(f'Train Set : {len(train_df)} recordings ({len(train_df["actor_id"].unique())} actors: {sorted(train_df["actor_id"].unique())})')
    print(f'Val Set   : {len(val_df)} recordings ({len(val_df["actor_id"].unique())} actors: {sorted(val_df["actor_id"].unique())})')
    print(f'Test Set  : {len(test_df)} recordings ({len(test_df["actor_id"].unique())} actors: {sorted(test_df["actor_id"].unique())})')
    print(f'X_train shape: {X_tr.shape}, y_train shape: {y_tr.shape}')
    print(f'X_val shape  : {X_va.shape}, y_val shape  : {y_va.shape}')
    print(f'X_test shape : {X_te.shape}, y_test shape : {y_te.shape}')
    print('✓ Speaker-independent split verified successfully!')
