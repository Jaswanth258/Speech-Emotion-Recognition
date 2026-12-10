"""
Automated unit tests for src/evaluation.py module.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pandas as pd
from src.data_split import get_speaker_split
from src.scaling import fit_and_transform_features
from src.evaluation import build_final_leaderboard, get_frozen_model_config, evaluate_final_heldout_test


def test_build_final_leaderboard():
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=None)

    # Build leaderboard
    df_lead = build_final_leaderboard(X_tr_sc, y_tr, X_va_sc, y_va, save_csv_path=None)

    assert isinstance(df_lead, pd.DataFrame)
    assert len(df_lead) == 3
    assert 'Model' in df_lead.columns
    assert 'Macro F1' in df_lead.columns
    assert 'Validation Accuracy' in df_lead.columns

    # Verify winning model is MLP Neural Network
    assert df_lead['Model'].iloc[0] == 'Tuned MLP Neural Network'
    assert df_lead['Macro F1'].iloc[0] >= df_lead['Macro F1'].iloc[-1]


def test_frozen_model_config():
    config = get_frozen_model_config()
    assert isinstance(config, dict)
    assert config['model_type'] == 'MLPClassifier'
    assert config['hidden_layer_sizes'] == (64, 32)
    assert config['alpha'] == 0.0001


def test_evaluate_final_heldout_test():
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path=None)

    # Verify speaker disjointness
    tr_actors = set(tr_df['actor_id'])
    va_actors = set(va_df['actor_id'])
    te_actors = set(te_df['actor_id'])

    assert len(tr_actors.intersection(te_actors)) == 0
    assert len(va_actors.intersection(te_actors)) == 0

    # Single-pass test evaluation
    res = evaluate_final_heldout_test(X_tr_sc, y_tr, X_va_sc, y_va, X_te_sc, y_te, test_df=te_df, save_results_path=None, save_preds_path=None)

    assert 'test_metrics' in res
    assert 'comparison_df' in res
    assert res['test_metrics']['accuracy'] > 0.0
    assert res['test_metrics']['f1_macro'] > 0.0


if __name__ == '__main__':
    print('Running evaluation module unit tests...')
    test_build_final_leaderboard()
    print('test_build_final_leaderboard PASSED')
    test_frozen_model_config()
    print('test_frozen_model_config PASSED')
    test_evaluate_final_heldout_test()
    print('test_evaluate_final_heldout_test PASSED')
    print('All evaluation unit tests passed cleanly!')

