"""
Privacy evaluation: Train a classifier to distinguish real from synthetic data.
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from typing import Dict, Any

def evaluate_privacy(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    metadata: Dict[str, Any],
    args: Dict[str, Any]
):
    """
    Performs a privacy evaluation by training a classifier to distinguish
    between real and synthetic data.

    Args:
        real_df (pd.DataFrame): The real training data.
        synthetic_df (pd.DataFrame): The generated synthetic data.
        metadata (Dict[str, Any]): Data metadata.
        args (Dict[str, Any]): Script arguments.
    """
    print("\n--- Starting Privacy Evaluation ---")

    # Prepare the dataset for classification
    real_df['is_synthetic'] = 0
    synthetic_df['is_synthetic'] = 1

    combined_df = pd.concat([real_df, synthetic_df], ignore_index=True)
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

    X = combined_df.drop(columns=['is_synthetic'])
    y = combined_df['is_synthetic']

    # Preprocessing pipeline
    numerical_features = metadata['numerical_cols']
    categorical_features = metadata['categorical_cols']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    # Create a full pipeline with preprocessing and classification
    # RandomForest is a strong classifier, providing a tough test for privacy.
    classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])

    # Evaluate using cross-validation for robustness
    print("Running 5-fold cross-validation to distinguish real vs. synthetic...")
    try:
        cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='roc_auc')

        mean_auroc = np.mean(cv_scores)
        std_auroc = np.std(cv_scores)

        print(f"Privacy AUROC (Real vs. Synthetic classification): {mean_auroc:.4f} +/- {std_auroc:.4f}")
        print("(A score close to 0.5 is ideal for privacy)")

        # Save results
        save_dir = os.path.join(args['eval_dir'], args['dataset'], 'privacy')
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'privacy_score.txt'), 'w') as f:
            f.write(f"AUROC (mean of 5-fold CV): {mean_auroc:.4f}\n")
            f.write(f"AUROC (std of 5-fold CV): {std_auroc:.4f}\n")

        print(f"Privacy score saved to {save_dir}")
        print("--- Privacy Evaluation Finished ---\n")

        return mean_auroc

    except Exception as e:
        print(f"Could not perform privacy evaluation. Error: {e}")
        return None
