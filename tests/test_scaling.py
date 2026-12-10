"""
Automated unit tests for src/scaling.py module.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from src.data_split import get_speaker_split
from src.scaling import fit_and_transform_features, load_scaler, verify_scaling


def test_scaling_dimensions_and_stats():
    _, _, _, X_tr, X_va, X_te, _, _, _ = get_speaker_split(random_state=42)

    X_tr_sc, X_va_sc, X_te_sc, scaler = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path='data/scaler.pkl')

    assert X_tr_sc.shape == (960, 360)
    assert X_va_sc.shape == (240, 360)
    assert X_te_sc.shape == (240, 360)

    assert verify_scaling(X_tr_sc, X_va_sc, X_te_sc) is True

    # Check that training feature means are approx 0
    np.testing.assert_allclose(np.mean(X_tr_sc, axis=0), 0, atol=1e-6)

    # Check that training feature stds are approx 1
    np.testing.assert_allclose(np.std(X_tr_sc, axis=0), 1, atol=1e-6)


def test_scaler_persistence_and_loading():
    _, _, _, X_tr, X_va, X_te, _, _, _ = get_speaker_split(random_state=42)

    scaler_path = Path('data/scaler.pkl')
    X_tr_sc1, _, _, scaler1 = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=scaler_path)

    assert scaler_path.exists()

    loaded_scaler = load_scaler(scaler_path)
    X_tr_sc2 = loaded_scaler.transform(X_tr)

    np.testing.assert_array_almost_equal(X_tr_sc1, X_tr_sc2)


if __name__ == '__main__':
    print('Running feature scaling unit tests...')
    test_scaling_dimensions_and_stats()
    print('test_scaling_dimensions_and_stats PASSED')
    test_scaler_persistence_and_loading()
    print('test_scaler_persistence_and_loading PASSED')
    print('All feature scaling unit tests passed cleanly!')
