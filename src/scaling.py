"""
Feature scaling module for RAVDESS Speaker Emotion Recognition (SER).

This module standardizes features using StandardScaler fitted strictly on the training set
to prevent data leakage into validation and test sets.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

from src.data_split import get_speaker_split


def fit_and_transform_features(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    scaler_save_path: str | Path = 'data/scaler.pkl'
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit StandardScaler ONLY on X_train, then transform X_train, X_val, and X_test.
    Saves the fitted scaler to scaler_save_path for inference.

    Parameters:
        X_train (np.ndarray): Training feature matrix of shape (N_train, D).
        X_val (np.ndarray): Validation feature matrix of shape (N_val, D).
        X_test (np.ndarray): Test feature matrix of shape (N_test, D).
        scaler_save_path (str | Path): Destination path for saving fitted scaler.

    Returns:
        tuple containing:
            - X_train_scaled (np.ndarray)
            - X_val_scaled (np.ndarray)
            - X_test_scaled (np.ndarray)
            - scaler (StandardScaler): Fitted scaler object.
    """
    scaler = StandardScaler()

    # CRITICAL: Fit scaler ONLY on training data to prevent data leakage
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform validation and test data using the SAME fitted parameters (mu_train, sigma_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Save fitted scaler for downstream model evaluation and deployment
    if scaler_save_path is not None:
        save_p = Path(scaler_save_path)
        if not save_p.parent.exists() and Path(f'../{scaler_save_path}').parent.exists():
            save_p = Path(f'../{scaler_save_path}')
        save_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, save_p)
        print(f'Fitted StandardScaler saved successfully to {save_p}')

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def load_scaler(scaler_path: str | Path = 'data/scaler.pkl') -> StandardScaler:
    """
    Load a pre-fitted StandardScaler from disk.

    Parameters:
        scaler_path (str | Path): Path to saved scaler pickle.

    Returns:
        StandardScaler: Fitted scaler object.
    """
    p = Path(scaler_path)
    if not p.exists() and Path(f'../{scaler_path}').exists():
        p = Path(f'../{scaler_path}')
    return joblib.load(p)


def verify_scaling(X_train_scaled: np.ndarray, X_val_scaled: np.ndarray, X_test_scaled: np.ndarray) -> bool:
    """
    Validate that training features are standardized (mean approx 0, std approx 1)
    and zero NaNs or Infs exist.

    Parameters:
        X_train_scaled (np.ndarray): Scaled training matrix.
        X_val_scaled (np.ndarray): Scaled validation matrix.
        X_test_scaled (np.ndarray): Scaled test matrix.

    Returns:
        bool: True if verification passes.
    """
    train_means = np.mean(X_train_scaled, axis=0)
    train_stds = np.std(X_train_scaled, axis=0)

    # Check 1: Training means approx 0
    assert np.allclose(train_means, 0, atol=1e-6), 'Training feature means are not 0!'

    # Check 2: Training stds approx 1
    assert np.allclose(train_stds, 1, atol=1e-6), 'Training feature stds are not 1!'

    # Check 3: Zero NaNs across all splits
    assert not np.isnan(X_train_scaled).any(), 'NaNs found in X_train_scaled!'
    assert not np.isnan(X_val_scaled).any(), 'NaNs found in X_val_scaled!'
    assert not np.isnan(X_test_scaled).any(), 'NaNs found in X_test_scaled!'

    # Check 4: Zero Infs across all splits
    assert not np.isinf(X_train_scaled).any(), 'Infs found in X_train_scaled!'
    assert not np.isinf(X_val_scaled).any(), 'Infs found in X_val_scaled!'
    assert not np.isinf(X_test_scaled).any(), 'Infs found in X_test_scaled!'

    return True


if __name__ == '__main__':
    print('Loading speaker-independent dataset split...')
    train_df, val_df, test_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)

    print('Fitting StandardScaler on X_train and transforming splits...')
    X_tr_sc, X_va_sc, X_te_sc, scaler = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path='data/scaler.pkl')

    assert verify_scaling(X_tr_sc, X_va_sc, X_te_sc) is True

    print('=== Scaling Verification Summary ===')
    print(f'X_train_scaled shape : {X_tr_sc.shape} | Mean: {np.mean(X_tr_sc):.6f} | Std: {np.std(X_tr_sc):.6f}')
    print(f'X_val_scaled shape   : {X_va_sc.shape} | Mean: {np.mean(X_va_sc):.4f} | Std: {np.std(X_va_sc):.4f}')
    print(f'X_test_scaled shape  : {X_te_sc.shape} | Mean: {np.mean(X_te_sc):.4f} | Std: {np.std(X_te_sc):.4f}')
    print('✓ Feature scaling complete and verified with zero data leakage!')
