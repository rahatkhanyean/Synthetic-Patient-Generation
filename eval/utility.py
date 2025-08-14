"""
Utility evaluation: Train on Synthetic, Test on Real (TSTR).
"""
import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from typing import Dict, Any

def evaluate_utility_tstr(
    real_train_df: pd.DataFrame,
    real_test_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    metadata: Dict[str, Any],
    args: Dict[str, Any]
):
    """
    Performs the TSTR evaluation and a TRTR benchmark.

    1. TSTR: Trains a classifier on synthetic data and evaluates it on real test data.
    2. TRTR: Trains a classifier on real training data and evaluates it on real test data.

    Args:
        real_train_df (pd.DataFrame): The real training data.
        real_test_df (pd.DataFrame): The real test data.
        synthetic_df (pd.DataFrame): The generated synthetic data.
        metadata (Dict[str, Any]): Data metadata.
        args (Dict[str, Any]): Script arguments.
    """
    print("\n--- Starting Utility Evaluation (TSTR) ---")

    target_col = metadata['target_col']
    if target_col is None:
        print("No target column specified in metadata. Skipping utility evaluation.")
        return

    # Ensure target column is not in feature list
    feature_cols = [c for c in real_train_df.columns if c != target_col]

    # Separate features and target
    X_synth = synthetic_df[feature_cols]
    y_synth = synthetic_df[target_col]

    X_real_train = real_train_df[feature_cols]
    y_real_train = real_train_df[target_col]

    X_real_test = real_test_df[feature_cols]
    y_real_test = real_test_df[target_col]

    # Preprocessing pipeline
    numerical_features = [c for c in metadata['numerical_cols'] if c != target_col]
    categorical_features = [c for c in metadata['categorical_cols'] if c != target_col]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    # --- TSTR Evaluation ---
    print("Running TSTR (Train on Synthetic, Test on Real)...")

    # Fit preprocessor on synthetic data
    X_synth_processed = preprocessor.fit_transform(X_synth)

    # Apply same transformation to real test data
    X_real_test_processed_for_tstr = preprocessor.transform(X_real_test)

    # Train model
    model_tstr = LogisticRegression(max_iter=1000, random_state=42)
    model_tstr.fit(X_synth_processed, y_synth)

    # Evaluate
    y_pred_proba_tstr = model_tstr.predict_proba(X_real_test_processed_for_tstr)[:, 1]
    auroc_tstr = roc_auc_score(y_real_test, y_pred_proba_tstr)

    print(f"TSTR AUROC: {auroc_tstr:.4f}")

    # --- TRTR Benchmark ---
    print("Running TRTR (Train on Real, Test on Real) for benchmark...")

    # Fit preprocessor on real training data
    X_real_train_processed = preprocessor.fit_transform(X_real_train)

    # Apply same transformation to real test data
    X_real_test_processed_for_trtr = preprocessor.transform(X_real_test)

    # Train model
    model_trtr = LogisticRegression(max_iter=1000, random_state=42)
    model_trtr.fit(X_real_train_processed, y_real_train)

    # Evaluate
    y_pred_proba_trtr = model_trtr.predict_proba(X_real_test_processed_for_trtr)[:, 1]
    auroc_trtr = roc_auc_score(y_real_test, y_pred_proba_trtr)

    print(f"TRTR (Benchmark) AUROC: {auroc_trtr:.4f}")

    # Save results
    save_dir = os.path.join(args['eval_dir'], args['dataset'], 'utility')
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'utility_scores.txt'), 'w') as f:
        f.write(f"TSTR AUROC: {auroc_tstr:.4f}\n")
        f.write(f"TRTR AUROC (Benchmark): {auroc_trtr:.4f}\n")

    print(f"Utility scores saved to {save_dir}")
    print("--- Utility Evaluation Finished ---\n")

    return auroc_tstr, auroc_trtr
