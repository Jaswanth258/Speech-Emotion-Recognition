"""
Machine learning model training and evaluation engine for RAVDESS Speaker Emotion Recognition (SER).

This module encapsulates baseline model training (SVM), evaluation metrics computation
(Accuracy, Macro F1, Precision, Recall), confusion matrix generation, and support vector auditing.
"""

import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data_split import get_speaker_split
from src.scaling import fit_and_transform_features


EMOTION_NAMES = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']


def train_svm_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 1.0,
    kernel: str = 'rbf',
    gamma: str | float = 'scale',
    random_state: int = 42
) -> tuple[SVC, float]:
    """
    Train baseline Support Vector Machine (SVM) classifier strictly on X_train, y_train.

    Parameters:
        X_train (np.ndarray): Scaled training features of shape (N_train, D).
        y_train (np.ndarray): Training target labels of shape (N_train,).
        C (float): Regularization parameter (default: 1.0).
        kernel (str): Kernel type (default: 'rbf').
        gamma (str | float): Kernel coefficient (default: 'scale').
        random_state (int): Random seed (default: 42).

    Returns:
        tuple containing:
            - model (SVC): Fitted Support Vector Classifier.
            - runtime (float): Training time in seconds.
    """
    model = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        random_state=random_state
    )

    t0 = time.time()
    model.fit(X_train, y_train)
    runtime = time.time() - t0

    return model, runtime


def evaluate_classifier(
    model,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    target_names: list[str] = EMOTION_NAMES
) -> tuple[dict, np.ndarray, str]:
    """
    Evaluate fitted classifier on validation or test dataset.

    Parameters:
        model: Fitted scikit-learn estimator.
        X_eval (np.ndarray): Scaled evaluation feature matrix.
        y_eval (np.ndarray): Evaluation target labels.
        target_names (list[str]): Class emotion names.

    Returns:
        tuple containing:
            - metrics (dict): Summary metrics (accuracy, macro_precision, macro_recall, macro_f1).
            - cm (np.ndarray): 2D confusion matrix of shape (8, 8).
            - report_text (str): Formatted classification report string.
    """
    y_pred = model.predict(X_eval)

    acc = accuracy_score(y_eval, y_pred)
    prec_macro = precision_score(y_eval, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_eval, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_eval, y_pred, average='macro', zero_division=0)

    prec_weighted = precision_score(y_eval, y_pred, average='weighted', zero_division=0)
    rec_weighted = recall_score(y_eval, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_eval, y_pred, average='weighted', zero_division=0)

    report_text = classification_report(
        y_eval,
        y_pred,
        target_names=target_names,
        digits=4,
        zero_division=0
    )

    cm = confusion_matrix(y_eval, y_pred)

    metrics = {
        'accuracy': float(acc),
        'precision_macro': float(prec_macro),
        'recall_macro': float(rec_macro),
        'f1_macro': float(f1_macro),
        'precision_weighted': float(prec_weighted),
        'recall_weighted': float(rec_weighted),
        'f1_weighted': float(f1_weighted)
    }

    return metrics, cm, report_text



def get_support_vector_info(svm_model: SVC) -> dict:
    """
    Extract support vector statistics from a fitted Support Vector Classifier.

    Parameters:
        svm_model (SVC): Fitted SVC instance.

    Returns:
        dict: Support vector counts per class and total support vectors.
    """
    n_sv_per_class = dict(zip(EMOTION_NAMES, svm_model.n_support_.tolist()))
    total_sv = int(svm_model.n_support_.sum())

    return {
        'total_support_vectors': total_sv,
        'support_vectors_per_class': n_sv_per_class,
        'support_vector_indices': svm_model.support_
    }


def tune_svm_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    c_values: list[float] = [0.1, 1.0, 10.0, 100.0],
    gamma_values: list[str | float] = ['scale', 0.001, 0.01, 0.1],
    save_csv_path: str | Path = 'data/svm_tuning_results.csv',
    random_state: int = 42
) -> pd.DataFrame:
    """
    Perform grid search tuning for RBF SVM over specified C and gamma parameter values.

    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training target labels.
        X_val (np.ndarray): Scaled validation features.
        y_val (np.ndarray): Validation target labels.
        c_values (list[float]): List of C hyperparameter values to test.
        gamma_values (list[str | float]): List of gamma hyperparameter values to test.
        save_csv_path (str | Path): Path to save results CSV artifact.
        random_state (int): Random seed (default: 42).

    Returns:
        pd.DataFrame: Results table sorted by f1_macro descending and accuracy descending.
    """
    results = []

    for C in c_values:
        for gamma in gamma_values:
            model, runtime = train_svm_baseline(
                X_train, y_train, C=C, kernel='rbf', gamma=gamma, random_state=random_state
            )

            # Training accuracy for overfitting check
            train_acc = float(accuracy_score(y_train, model.predict(X_train)))

            # Validation metrics
            metrics, _, _ = evaluate_classifier(model, X_val, y_val)
            val_acc = metrics['accuracy']
            gen_gap = float(train_acc - val_acc)
            sv_info = get_support_vector_info(model)

            gamma_str = str(gamma) if isinstance(gamma, str) else f'{gamma}'

            results.append({
                'C': float(C),
                'gamma': gamma_str,
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'generalization_gap': gen_gap,
                'val_precision_macro': metrics['precision_macro'],
                'val_recall_macro': metrics['recall_macro'],
                'val_f1_macro': metrics['f1_macro'],
                'total_sv': sv_info['total_support_vectors'],
                'runtime_sec': float(runtime)
            })

    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(by=['val_f1_macro', 'val_accuracy'], ascending=[False, False]).reset_index(drop=True)

    if save_csv_path:
        out_path = Path(save_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_res.to_csv(out_path, index=False)
        print(f'Saved SVM tuning results to {out_path}')

    return df_res



def train_rf_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 200,
    random_state: int = 42,
    n_jobs: int = -1
) -> tuple[RandomForestClassifier, float]:
    """
    Train baseline Random Forest classifier strictly on X_train, y_train.

    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training target labels.
        n_estimators (int): Number of trees in forest (default: 200).
        random_state (int): Random seed (default: 42).
        n_jobs (int): Number of parallel jobs (default: -1).

    Returns:
        tuple containing:
            - model (RandomForestClassifier): Fitted Random Forest.
            - runtime (float): Training runtime in seconds.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs
    )

    t0 = time.time()
    model.fit(X_train, y_train)
    runtime = time.time() - t0

    return model, runtime


def get_feature_importances(
    rf_model: RandomForestClassifier,
    feature_names: list[str],
    top_n: int = 20
) -> pd.DataFrame:
    """
    Extract Mean Decrease in Impurity (MDI) feature importances from a trained Random Forest.

    Parameters:
        rf_model (RandomForestClassifier): Trained Random Forest instance.
        feature_names (list[str]): List of feature column names.
        top_n (int): Number of top features to return (default: 20).

    Returns:
        pd.DataFrame: DataFrame containing top_n features sorted by importance descending.
    """
    importances = rf_model.feature_importances_
    df_imp = pd.DataFrame({
        'feature_name': feature_names,
        'importance': importances
    })
    df_imp = df_imp.sort_values(by='importance', ascending=False).reset_index(drop=True)
    return df_imp.head(top_n)


def tune_rf_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_estimators_list: list[int] = [200, 400],
    max_depth_list: list[int | None] = [None, 10, 20],
    min_samples_leaf_list: list[int] = [1, 2, 5],
    max_features: str = 'sqrt',
    save_csv_path: str | Path = 'data/rf_tuning_results.csv',
    random_state: int = 42,
    n_jobs: int = -1
) -> pd.DataFrame:
    """
    Perform targeted hyperparameter tuning for RandomForestClassifier over 18 configurations.

    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training target labels.
        X_val (np.ndarray): Scaled validation features.
        y_val (np.ndarray): Validation target labels.
        n_estimators_list (list[int]): List of tree counts to test.
        max_depth_list (list[int | None]): List of max tree depths to test.
        min_samples_leaf_list (list[int]): List of minimum samples per leaf node to test.
        max_features (str): Feature subsampling strategy (default: 'sqrt').
        save_csv_path (str | Path): Path to save results CSV artifact.
        random_state (int): Random seed (default: 42).
        n_jobs (int): Parallel CPU cores (default: -1).

    Returns:
        pd.DataFrame: Results table sorted by val_f1_macro descending and val_accuracy descending.
    """
    results = []

    for n_est in n_estimators_list:
        for depth in max_depth_list:
            for min_leaf in min_samples_leaf_list:
                model = RandomForestClassifier(
                    n_estimators=n_est,
                    max_depth=depth,
                    min_samples_leaf=min_leaf,
                    max_features=max_features,
                    random_state=random_state,
                    n_jobs=n_jobs
                )

                t0 = time.time()
                model.fit(X_train, y_train)
                runtime = time.time() - t0

                train_acc = float(accuracy_score(y_train, model.predict(X_train)))
                metrics, _, _ = evaluate_classifier(model, X_val, y_val)
                val_acc = metrics['accuracy']
                gen_gap = float(train_acc - val_acc)

                depth_str = str(depth) if depth is not None else 'None'

                results.append({
                    'n_estimators': int(n_est),
                    'max_depth': depth_str,
                    'min_samples_leaf': int(min_leaf),
                    'max_features': max_features,
                    'train_accuracy': train_acc,
                    'val_accuracy': val_acc,
                    'generalization_gap': gen_gap,
                    'val_precision_macro': metrics['precision_macro'],
                    'val_recall_macro': metrics['recall_macro'],
                    'val_f1_macro': metrics['f1_macro'],
                    'runtime_sec': float(runtime)
                })

    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(by=['val_f1_macro', 'val_accuracy'], ascending=[False, False]).reset_index(drop=True)

    if save_csv_path:
        out_path = Path(save_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_res.to_csv(out_path, index=False)
        print(f'Saved RF tuning results to {out_path}')

    return df_res



def train_mlp_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_layer_sizes: tuple[int, ...] = (128, 64),
    activation: str = 'relu',
    solver: str = 'adam',
    alpha: float = 0.0001,
    batch_size: int | str = 32,
    learning_rate_init: float = 0.001,
    max_iter: int = 300,
    early_stopping: bool = True,
    validation_fraction: float = 0.1,
    random_state: int = 42
) -> tuple[MLPClassifier, float]:
    """
    Train baseline Multi-Layer Perceptron (MLP) neural network strictly on X_train, y_train.

    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training target labels.
        hidden_layer_sizes (tuple[int, ...]): Hidden layer neuron dimensions (default: (128, 64)).
        activation (str): Hidden layer activation function (default: 'relu').
        solver (str): Optimization solver (default: 'adam').
        alpha (float): L2 penalty parameter (default: 0.0001).
        batch_size (int | str): Mini-batch size (default: 32).
        learning_rate_init (float): Initial learning rate (default: 0.001).
        max_iter (int): Maximum training epochs (default: 300).
        early_stopping (bool): Whether to use early stopping on internal train split (default: True).
        validation_fraction (float): Internal validation fraction from train set (default: 0.1).
        random_state (int): Random seed (default: 42).

    Returns:
        tuple containing:
            - model (MLPClassifier): Fitted MLP Neural Network.
            - runtime (float): Training runtime in seconds.
    """
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        solver=solver,
        alpha=alpha,
        batch_size=batch_size,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        early_stopping=early_stopping,
        validation_fraction=validation_fraction,
        random_state=random_state
    )

    t0 = time.time()
    model.fit(X_train, y_train)
    runtime = time.time() - t0

    return model, runtime


def tune_mlp_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    configs: list[dict] = None,
    save_csv_path: str | Path = 'data/mlp_tuning_results.csv',
    random_state: int = 42
) -> pd.DataFrame:
    """
    Perform targeted hyperparameter tuning for MLPClassifier over specified architectures and alpha values.

    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training target labels.
        X_val (np.ndarray): Scaled validation features.
        y_val (np.ndarray): Validation target labels.
        configs (list[dict]): List of config dicts containing 'hidden_layer_sizes' and 'alpha'.
        save_csv_path (str | Path): Path to save results CSV artifact.
        random_state (int): Random seed (default: 42).

    Returns:
        pd.DataFrame: Results table sorted by val_f1_macro descending.
    """
    if configs is None:
        configs = [
            {'hidden_layer_sizes': (64, 32), 'alpha': 0.0001},
            {'hidden_layer_sizes': (128, 64), 'alpha': 0.0001},
            {'hidden_layer_sizes': (128, 64), 'alpha': 0.001},
            {'hidden_layer_sizes': (128, 64), 'alpha': 0.01},
            {'hidden_layer_sizes': (64, 32), 'alpha': 0.001},
            {'hidden_layer_sizes': (64, 32), 'alpha': 0.01},
        ]

    results = []

    for cfg in configs:
        layers = cfg['hidden_layer_sizes']
        alpha = cfg['alpha']

        model, runtime = train_mlp_baseline(
            X_train=X_train,
            y_train=y_train,
            hidden_layer_sizes=layers,
            alpha=alpha,
            activation='relu',
            solver='adam',
            batch_size=32,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=random_state
        )

        # Training performance
        train_acc = float(accuracy_score(y_train, model.predict(X_train)))

        # Validation performance
        metrics, _, _ = evaluate_classifier(model, X_val, y_val)
        val_acc = metrics['accuracy']
        gen_gap = float(train_acc - val_acc)

        results.append({
            'hidden_layer_sizes': str(layers),
            'alpha': float(alpha),
            'train_accuracy': train_acc,
            'val_accuracy': val_acc,
            'generalization_gap': gen_gap,
            'val_precision_macro': metrics['precision_macro'],
            'val_recall_macro': metrics['recall_macro'],
            'val_f1_macro': metrics['f1_macro'],
            'n_iter': int(model.n_iter_),
            'final_loss': float(model.loss_),
            'runtime_sec': float(runtime)
        })

    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(by=['val_f1_macro', 'val_accuracy'], ascending=[False, False]).reset_index(drop=True)

    if save_csv_path:
        out_path = Path(save_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_res.to_csv(out_path, index=False)
        print(f'Saved MLP tuning results to {out_path}')

    return df_res


if __name__ == '__main__':
    from src.features import get_feature_names

    print('Loading speaker split and scaling features...')
    tr_df, va_df, te_df, X_tr, X_va, X_te, y_tr, y_va, y_te = get_speaker_split(random_state=42)
    X_tr_sc, X_va_sc, X_te_sc, _ = fit_and_transform_features(X_tr, X_va, X_te, scaler_save_path='data/scaler.pkl')

    print('Executing Targeted 6-Configuration MLP Grid Search...')
    df_mlp_grid = tune_mlp_grid(X_tr_sc, y_tr, X_va_sc, y_va)

    print('\n=== ALL 6 MLP CONFIGURATIONS (Sorted by Macro F1) ===')
    print(df_mlp_grid.to_string(index=False))




