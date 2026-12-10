"""
Automated unit tests for SVM hyperparameter tuning functions in src/models.py.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from src.data_split import get_speaker_split
from src.scaling import fit_and_transform_features
from src.models import tune_svm_grid, tune_mlp_grid, tune_rf_grid, train_svm_baseline, evaluate_classifier


def test_tune_svm_grid():
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=None)

    # Run grid tuning over 16 configurations
    df_grid = tune_svm_grid(X_tr_sc, y_tr, X_va_sc, y_va, c_values=[0.1, 1.0, 10.0, 100.0], gamma_values=['scale', 0.001, 0.01, 0.1], save_csv_path=None)

    assert isinstance(df_grid, pd.DataFrame)
    assert len(df_grid) == 16
    assert 'C' in df_grid.columns
    assert 'gamma' in df_grid.columns
    assert 'val_accuracy' in df_grid.columns
    assert 'val_f1_macro' in df_grid.columns

    # Verify best model is at index 0 (sorted descending by val_f1_macro)
    assert df_grid['val_f1_macro'].iloc[0] >= df_grid['val_f1_macro'].iloc[-1]


def test_tune_mlp_grid():
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=None)

    # Run targeted MLP tuning over 6 configurations
    df_grid = tune_mlp_grid(X_tr_sc, y_tr, X_va_sc, y_va, save_csv_path=None)

    assert isinstance(df_grid, pd.DataFrame)
    assert len(df_grid) == 6
    assert 'hidden_layer_sizes' in df_grid.columns
    assert 'alpha' in df_grid.columns
    assert 'generalization_gap' in df_grid.columns
    assert 'val_f1_macro' in df_grid.columns

    # Verify sorting
    assert df_grid['val_f1_macro'].iloc[0] >= df_grid['val_f1_macro'].iloc[-1]


def test_tune_rf_grid():
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=None)

    # Run targeted RF tuning over 18 configurations
    df_grid = tune_rf_grid(X_tr_sc, y_tr, X_va_sc, y_va, save_csv_path=None)

    assert isinstance(df_grid, pd.DataFrame)
    assert len(df_grid) == 18
    assert 'n_estimators' in df_grid.columns
    assert 'max_depth' in df_grid.columns
    assert 'min_samples_leaf' in df_grid.columns
    assert 'val_f1_macro' in df_grid.columns

    # Verify sorting
    assert df_grid['val_f1_macro'].iloc[0] >= df_grid['val_f1_macro'].iloc[-1]


if __name__ == '__main__':
    print('Running hyperparameter tuning unit tests...')
    test_tune_svm_grid()
    print('test_tune_svm_grid PASSED')
    test_tune_mlp_grid()
    print('test_tune_mlp_grid PASSED')
    test_tune_rf_grid()
    print('test_tune_rf_grid PASSED')
    print('All tuning unit tests passed cleanly!')


