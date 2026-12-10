"""
Evaluation engine for RAVDESS Speaker Emotion Recognition (SER).

This module encapsulates final validation-stage model comparison, leaderboard building,
model freezing, and test set protection logic.
"""

import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from src.data_split import get_speaker_split
from src.scaling import fit_and_transform_features
from src.models import (
    train_svm_baseline,
    train_rf_baseline,
    train_mlp_baseline,
    evaluate_classifier,
    EMOTION_NAMES
)


FROZEN_MODEL_CONFIG = {
    'model_type': 'MLPClassifier',
    'hidden_layer_sizes': (64, 32),
    'activation': 'relu',
    'solver': 'adam',
    'alpha': 0.0001,
    'batch_size': 32,
    'learning_rate_init': 0.001,
    'max_iter': 300,
    'early_stopping': True,
    'validation_fraction': 0.1,
    'random_state': 42
}


def get_frozen_model_config() -> dict:
    """
    Return the immutable configuration dictionary for the selected winning model.
    """
    return FROZEN_MODEL_CONFIG.copy()


def build_final_leaderboard(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    save_csv_path: str | Path = 'data/final_model_comparison.csv'
) -> pd.DataFrame:
    """
    Train and evaluate final candidate models on X_train and X_val, constructing the final leaderboard.

    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training target labels.
        X_val (np.ndarray): Scaled validation features.
        y_val (np.ndarray): Validation target labels.
        save_csv_path (str | Path): Path to save results CSV artifact.

    Returns:
        pd.DataFrame: Final comparison table sorted by val_f1_macro descending.
    """
    candidates = [
        {
            'model_name': 'Tuned SVM',
            'configuration': "kernel='rbf', C=10.0, gamma=0.001",
            'train_fn': lambda xt, yt: train_svm_baseline(xt, yt, C=10.0, kernel='rbf', gamma=0.001, random_state=42)
        },
        {
            'model_name': 'Tuned Random Forest',
            'configuration': "n_estimators=400, max_depth=None, min_samples_leaf=1",
            'train_fn': lambda xt, yt: train_rf_baseline(xt, yt, n_estimators=400, random_state=42, n_jobs=-1)
        },
        {
            'model_name': 'Tuned MLP Neural Network',
            'configuration': "hidden_layer_sizes=(64, 32), alpha=0.0001, early_stopping=True",
            'train_fn': lambda xt, yt: train_mlp_baseline(xt, yt, hidden_layer_sizes=(64, 32), alpha=0.0001, random_state=42)
        }
    ]

    results = []

    for item in candidates:
        model, runtime = item['train_fn'](X_train, y_train)

        train_acc = float(accuracy_score(y_train, model.predict(X_train)))
        metrics, _, _ = evaluate_classifier(model, X_val, y_val)
        val_acc = metrics['accuracy']
        gen_gap = float(train_acc - val_acc)

        results.append({
            'Model': item['model_name'],
            'Configuration': item['configuration'],
            'Training Accuracy': train_acc,
            'Validation Accuracy': val_acc,
            'Generalization Gap': gen_gap,
            'Macro Precision': metrics['precision_macro'],
            'Macro Recall': metrics['recall_macro'],
            'Macro F1': metrics['f1_macro'],
            'Training Runtime (s)': float(runtime)
        })

    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(by=['Macro F1', 'Validation Accuracy'], ascending=[False, False]).reset_index(drop=True)

    if save_csv_path:
        out_path = Path(save_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_res.to_csv(out_path, index=False)
        print(f'Saved final model comparison to {out_path}')

    return df_res


def evaluate_final_heldout_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_df: pd.DataFrame = None,
    save_results_path: str | Path = 'data/final_test_results.csv',
    save_preds_path: str | Path = 'data/final_test_predictions.csv'
) -> dict:
    """
    Perform a single-pass evaluation of the frozen winning model on the held-out test set.

    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training target labels.
        X_val (np.ndarray): Scaled validation features.
        y_val (np.ndarray): Validation target labels.
        X_test (np.ndarray): Scaled test features.
        y_test (np.ndarray): Test target labels.
        test_df (pd.DataFrame): Optional metadata DataFrame for test set.
        save_results_path (str | Path): Path to save summary test metrics CSV.
        save_preds_path (str | Path): Path to save prediction-level CSV.

    Returns:
        dict: Complete dictionary containing test metrics, comparison table, cm, and report.
    """
    # 1. Fit frozen model strictly on X_train, y_train
    model, runtime = train_mlp_baseline(
        X_train, y_train, hidden_layer_sizes=(64, 32), alpha=0.0001, random_state=42
    )

    # 2. Predict on validation and test sets
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    # 3. Validation metrics
    val_metrics, val_cm, val_report = evaluate_classifier(model, X_val, y_val)

    # 4. Test metrics
    test_metrics, test_cm, test_report = evaluate_classifier(model, X_test, y_test)

    # 5. Build metric comparison table
    metrics_list = [
        ('Accuracy', val_metrics['accuracy'], test_metrics['accuracy']),
        ('Macro Precision', val_metrics['precision_macro'], test_metrics['precision_macro']),
        ('Macro Recall', val_metrics['recall_macro'], test_metrics['recall_macro']),
        ('Macro F1', val_metrics['f1_macro'], test_metrics['f1_macro']),
        ('Weighted Precision', val_metrics['precision_weighted'], test_metrics['precision_weighted']),
        ('Weighted Recall', val_metrics['recall_weighted'], test_metrics['recall_weighted']),
        ('Weighted F1', val_metrics['f1_weighted'], test_metrics['f1_weighted'])
    ]

    comp_rows = []
    for name, v_val, t_val in metrics_list:
        diff = t_val - v_val
        comp_rows.append({
            'Metric': name,
            'Validation Set': float(v_val),
            'Held-Out Test Set': float(t_val),
            'Delta (Test - Validation)': float(diff)
        })

    df_comp = pd.DataFrame(comp_rows)

    # 6. Save results CSV artifacts
    if save_results_path:
        out_res = Path(save_results_path)
        out_res.parent.mkdir(parents=True, exist_ok=True)
        df_comp.to_csv(out_res, index=False)
        print(f'Saved final test results summary to {out_res}')

    if save_preds_path:
        out_preds = Path(save_preds_path)
        out_preds.parent.mkdir(parents=True, exist_ok=True)

        if test_df is not None:
            df_preds = test_df.copy()
            df_preds['y_true_label'] = [EMOTION_NAMES[i] for i in y_test]
            df_preds['y_pred_label'] = [EMOTION_NAMES[i] for i in y_test_pred]
            df_preds['y_true'] = y_test
            df_preds['y_pred'] = y_test_pred
            df_preds['is_correct'] = (y_test == y_test_pred)
        else:
            df_preds = pd.DataFrame({
                'y_true': y_test,
                'y_pred': y_test_pred,
                'y_true_label': [EMOTION_NAMES[i] for i in y_test],
                'y_pred_label': [EMOTION_NAMES[i] for i in y_test_pred],
                'is_correct': (y_test == y_test_pred)
            })

        df_preds.to_csv(out_preds, index=False)
        print(f'Saved prediction-level test results to {out_preds}')

    return {
        'model': model,
        'runtime': runtime,
        'y_test_pred': y_test_pred,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'comparison_df': df_comp,
        'test_confusion_matrix': test_cm,
        'test_classification_report': test_report
    }


if __name__ == '__main__':
    print('Loading speaker split and scaling features...')
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path='data/scaler.pkl')

    print('Building Final Validation Leaderboard...')
    df_leaderboard = build_final_leaderboard(X_tr_sc, y_tr, X_va_sc, y_va)

    print('\n=== FINAL VALIDATION MODEL LEADERBOARD ===')
    print(df_leaderboard.to_string(index=False))

    print('\nExecuting Single-Pass Held-Out Test Evaluation...')
    test_eval_res = evaluate_final_heldout_test(X_tr_sc, y_tr, X_va_sc, y_va, X_te_sc, y_te, test_df=te_df)

    print('\n=== VALIDATION VS HELD-OUT TEST METRIC COMPARISON ===')
    print(test_eval_res['comparison_df'].to_string(index=False))

    print('\n=== FINAL HELD-OUT TEST CLASSIFICATION REPORT ===')
    print(test_eval_res['test_classification_report'])

