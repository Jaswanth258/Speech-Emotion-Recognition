"""
Automated unit tests for src/data_split.py module.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from src.data_split import get_speaker_split, verify_speaker_split


def test_speaker_split_dimensions():
    train_df, val_df, test_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)

    assert len(train_df) == 960
    assert len(val_df) == 240
    assert len(test_df) == 240

    assert X_tr.shape == (960, 360)
    assert X_va.shape == (240, 360)
    assert X_te.shape == (240, 360)

    assert y_tr.shape == (960,)
    assert y_va.shape == (240,)
    assert y_te.shape == (240,)


def test_speaker_disjointness():
    train_df, val_df, test_df, _, _, _, _, _, _ = get_speaker_split(random_state=42)
    assert verify_speaker_split(train_df, val_df, test_df) is True

    train_actors = set(train_df['actor_id'].unique())
    val_actors = set(val_df['actor_id'].unique())
    test_actors = set(test_df['actor_id'].unique())

    assert len(train_actors) == 16
    assert len(val_actors) == 4
    assert len(test_actors) == 4

    assert len(train_actors.intersection(val_actors)) == 0
    assert len(train_actors.intersection(test_actors)) == 0
    assert len(val_actors.intersection(test_actors)) == 0


def test_reproducibility():
    _, _, _, X_tr1, _, _, y_tr1, _, _ = get_speaker_split(random_state=42)
    _, _, _, X_tr2, _, _, y_tr2, _, _ = get_speaker_split(random_state=42)

    np.testing.assert_array_equal(X_tr1, X_tr2)
    np.testing.assert_array_equal(y_tr1, y_tr2)


if __name__ == '__main__':
    print('Running speaker split unit tests...')
    test_speaker_split_dimensions()
    print('test_speaker_split_dimensions PASSED')
    test_speaker_disjointness()
    print('test_speaker_disjointness PASSED')
    test_reproducibility()
    print('test_reproducibility PASSED')
    print('All speaker split unit tests passed cleanly!')
