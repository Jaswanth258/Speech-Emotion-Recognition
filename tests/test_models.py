"""
Automated unit tests for src/models.py module.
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
from src.models import (
    train_svm_baseline,
    train_rf_baseline,
    train_mlp_baseline,
    evaluate_classifier,
    get_support_vector_info,
    get_feature_importances
)
from src.features import get_feature_names


def test_svm_baseline_training_and_eval():
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=None)

    # Train SVM model
    svm_model, runtime = train_svm_baseline(X_tr_sc, y_tr, C=1.0, kernel='rbf', gamma='scale', random_state=42)

    assert svm_model is not None
    assert runtime > 0

    # Evaluate on validation set
    metrics, cm, report_str = evaluate_classifier(svm_model, X_va_sc, y_va)

    assert 'accuracy' in metrics
    assert 'f1_macro' in metrics
    assert 0.0 <= metrics['accuracy'] <= 1.0
    assert 0.0 <= metrics['f1_macro'] <= 1.0

    assert isinstance(cm, np.ndarray)
    assert cm.shape == (8, 8)

    assert isinstance(report_str, str)
    assert len(report_str) > 0

    # Extract support vector info
    sv_info = get_support_vector_info(svm_model)
    assert 'total_support_vectors' in sv_info
    assert sv_info['total_support_vectors'] > 0
    assert len(sv_info['support_vectors_per_class']) == 8


def test_rf_baseline_training_and_eval():
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=None)

    # Train Random Forest model
    rf_model, runtime = train_rf_baseline(X_tr_sc, y_tr, n_estimators=200, random_state=42)

    assert rf_model is not None
    assert runtime > 0

    # Evaluate on validation set
    metrics, cm, report_str = evaluate_classifier(rf_model, X_va_sc, y_va)

    assert 'accuracy' in metrics
    assert 'f1_macro' in metrics
    assert 0.0 <= metrics['accuracy'] <= 1.0
    assert 0.0 <= metrics['f1_macro'] <= 1.0

    assert isinstance(cm, np.ndarray)
    assert cm.shape == (8, 8)

    # Extract feature importances
    names = get_feature_names()
    top20 = get_feature_importances(rf_model, names, top_n=20)
    assert len(top20) == 20
    assert top20['importance'].sum() > 0


def test_mlp_baseline_training_and_eval():
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=None)

    # Train MLP model
    mlp_model, runtime = train_mlp_baseline(X_tr_sc, y_tr)

    assert mlp_model is not None
    assert runtime > 0
    assert hasattr(mlp_model, 'n_iter_')
    assert hasattr(mlp_model, 'loss_')
    assert hasattr(mlp_model, 'loss_curve_')

    # Evaluate on validation set
    metrics, cm, report_str = evaluate_classifier(mlp_model, X_va_sc, y_va)

    assert 'accuracy' in metrics
    assert 'f1_macro' in metrics
    assert 0.0 <= metrics['accuracy'] <= 1.0
    assert 0.0 <= metrics['f1_macro'] <= 1.0

    assert isinstance(cm, np.ndarray)
    assert cm.shape == (8, 8)


if __name__ == '__main__':
    print('Running baseline model unit tests...')
    test_svm_baseline_training_and_eval()
    print('test_svm_baseline_training_and_eval PASSED')
    test_rf_baseline_training_and_eval()
    print('test_rf_baseline_training_and_eval PASSED')
    test_mlp_baseline_training_and_eval()
    print('test_mlp_baseline_training_and_eval PASSED')
    print('All baseline model unit tests passed cleanly!')


