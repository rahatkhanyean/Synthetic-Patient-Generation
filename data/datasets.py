"""
Data loading and preprocessing for UCI datasets.
- ACTG-175
- Wisconsin Breast Cancer Diagnostic
"""
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from typing import Tuple, Dict, Any, List

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.datasets import load_breast_cancer
from ucimlrepo import fetch_ucirepo

DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

def get_actg_data() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fetches, processes, and returns the ACTG-175 dataset.

    This dataset contains information from a clinical trial and has a mix of
    data types and some missing values.

    Returns:
        Tuple containing:
        - pd.DataFrame: The cleaned and processed dataframe.
        - Dict[str, Any]: A metadata dictionary with column information.
    """
    print("Fetching ACTG-175 dataset...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch from UCI repository
    aids_clinical_trials_group_study_175 = fetch_ucirepo(id=8)
    df = aids_clinical_trials_group_study_175.data.features

    # Define columns based on dataset documentation
    numerical_cols = [
        'age', 'wtkg', 'karnof', 'cd40', 'cd420', 'cd80', 'cd820'
    ]
    categorical_cols = [
        'gender', 'hemo', 'homo', 'drugs', 'symptom', 'race', 'strat'
    ]
    target_col = 'cd420' # Using cd4 count at 20 weeks as an example target

    # Keep only relevant columns
    df = df[numerical_cols + categorical_cols]

    # Simple imputation for missing values
    for col in numerical_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col].fillna(df[col].median(), inplace=True)

    for col in categorical_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)

    # Ensure correct types
    df[numerical_cols] = df[numerical_cols].astype(np.float32)
    df[categorical_cols] = df[categorical_cols].astype('category')

    metadata = {
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "target_col": target_col,
        "name": "actg"
    }

    return df, metadata

def get_smoke_test_data() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generates a tiny synthetic dataset for smoke testing."""
    print("Generating smoke test data...")
    df = pd.DataFrame({
        'num1': np.random.randn(100),
        'num2': np.random.randn(100),
        'cat1': np.random.choice(['A', 'B', 'C'], 100),
        'cat2': np.random.choice(['X', 'Y'], 100),
        'target': np.random.randint(0, 2, 100)
    })
    df['num1'] = df['num1'].astype(np.float32)
    df['num2'] = df['num2'].astype(np.float32)
    df[['cat1', 'cat2', 'target']] = df[['cat1', 'cat2', 'target']].astype('category')

    metadata = {
        "numerical_cols": ['num1', 'num2'],
        "categorical_cols": ['cat1', 'cat2'],
        "target_col": 'target',
        "name": "smoke_test"
    }
    return df, metadata

def get_breast_cancer_data() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fetches, processes, and returns the Wisconsin Breast Cancer dataset.

    This dataset is clean, with all features being numerical.

    Returns:
        Tuple containing:
        - pd.DataFrame: The cleaned and processed dataframe.
        - Dict[str, Any]: A metadata dictionary with column information.
    """
    print("Fetching Wisconsin Breast Cancer dataset...")
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    df.columns = [col.replace(' ', '_') for col in df.columns]

    target_col = 'target'
    numerical_cols = [col for col in df.columns if col != target_col]

    df[numerical_cols] = df[numerical_cols].astype(np.float32)
    df[target_col] = df[target_col].astype('category')

    metadata = {
        "numerical_cols": numerical_cols,
        "categorical_cols": [],
        "target_col": target_col,
        "name": "breast_cancer"
    }
    return df, metadata

def load_and_preprocess_data(
    dataset_name: str,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Main function to load a dataset, split it, and save the processed splits.

    If processed files already exist, they are loaded directly. Otherwise,
    the data is fetched, processed, and saved.

    Args:
        dataset_name (str): Name of the dataset, 'actg' or 'breast_cancer'.
        val_size (float): Proportion of the dataset to include in the validation split.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed for reproducibility.

    Returns:
        Tuple containing:
        - pd.DataFrame: Training data.
        - pd.DataFrame: Validation data.
        - pd.DataFrame: Test data.
        - Dict[str, Any]: Metadata dictionary.
    """
    dataset_dir = PROCESSED_DIR / dataset_name

    # More robust check for cached data
    required_files = ["train.csv", "val.csv", "test.csv", "metadata.pkl"]
    cache_is_complete = dataset_dir.exists() and all(
        (dataset_dir / f).exists() for f in required_files
    )

    if cache_is_complete:
        print(f"Loading pre-processed '{dataset_name}' data from cache...")
        train_df = pd.read_csv(dataset_dir / "train.csv")
        val_df = pd.read_csv(dataset_dir / "val.csv")
        test_df = pd.read_csv(dataset_dir / "test.csv")

        with open(dataset_dir / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)

        return train_df, val_df, test_df, metadata

    print(f"Processing '{dataset_name}' data from scratch...")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name == 'actg':
        df, metadata = get_actg_data()
    elif dataset_name == 'breast_cancer':
        df, metadata = get_breast_cancer_data()
    elif dataset_name == 'smoke_test':
        df, metadata = get_smoke_test_data()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Save metadata
    with open(dataset_dir / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    # Stratify on a key column if possible (e.g., target or a key categorical)
    stratify_col = None
    if metadata['target_col'] in df.columns:
        stratify_col = df[metadata['target_col']]
    elif len(metadata['categorical_cols']) > 0:
        stratify_col = df[metadata['categorical_cols'][0]]

    # Split data
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col
    )

    # Adjust val_size for the remaining data
    val_size_adjusted = val_size / (1.0 - test_size)

    stratify_col_train_val = None
    if stratify_col is not None:
        stratify_col_train_val = train_val_df[stratify_col.name]

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=stratify_col_train_val
    )

    # Save splits
    train_df.to_csv(dataset_dir / "train.csv", index=False)
    val_df.to_csv(dataset_dir / "val.csv", index=False)
    test_df.to_csv(dataset_dir / "test.csv", index=False)

    print(f"Data saved to {dataset_dir}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    return train_df, val_df, test_df, metadata

if __name__ == '__main__':
    # Example usage:
    load_and_preprocess_data('breast_cancer')
    load_and_preprocess_data('actg')
