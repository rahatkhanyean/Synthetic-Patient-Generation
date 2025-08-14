"""
Fidelity evaluation: Comparing statistical properties of real vs. synthetic data.
- Marginal distributions
- Pairwise correlation heatmap
"""
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Dict, Any

from data.datasets import load_and_preprocess_data

def plot_marginal_distributions(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    metadata: Dict[str, Any],
    save_dir: str
):
    """Plots and saves marginal distributions for each column."""
    print("Plotting marginal distributions...")
    num_cols = metadata['numerical_cols']
    cat_cols = metadata['categorical_cols']

    for col in num_cols:
        plt.figure(figsize=(8, 5))
        sns.histplot(real_df[col], color="blue", label='Real', kde=True, stat="density", common_norm=False)
        sns.histplot(synthetic_df[col], color="red", label='Synthetic', kde=True, stat="density", common_norm=False)
        plt.title(f'Marginal Distribution for {col}')
        plt.legend()
        plt.savefig(os.path.join(save_dir, f'marginal_{col}.png'))
        plt.close()

    for col in cat_cols:
        plt.figure(figsize=(10, 6))

        real_counts = real_df[col].value_counts(normalize=True).rename('Real')
        synth_counts = synthetic_df[col].value_counts(normalize=True).rename('Synthetic')

        df_plot = pd.concat([real_counts, synth_counts], axis=1).fillna(0)
        df_plot.plot(kind='bar', title=f'Marginal Distribution for {col}')

        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'marginal_{col}.png'))
        plt.close()
    print("Marginal distribution plots saved.")

def plot_correlation_heatmap(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    metadata: Dict[str, Any],
    save_dir: str
):
    """Plots and saves side-by-side correlation heatmaps."""
    print("Plotting correlation heatmaps...")
    num_cols = metadata['numerical_cols']

    # Calculate correlation matrices
    real_corr = real_df[num_cols].corr()
    synth_corr = synthetic_df[num_cols].corr()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    sns.heatmap(real_corr, ax=ax1, cmap='viridis', annot=False)
    ax1.set_title('Real Data Correlation')

    sns.heatmap(synth_corr, ax=ax2, cmap='viridis', annot=False)
    ax2.set_title('Synthetic Data Correlation')

    plt.suptitle('Pairwise Correlation Heatmaps')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(save_dir, 'correlation_heatmap.png'))
    plt.close()
    print("Correlation heatmap saved.")

def evaluate_fidelity(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    metadata: Dict[str, Any],
    args: Dict[str, Any]
):
    """
    Main function to run all fidelity evaluations.

    Args:
        real_df (pd.DataFrame): The real training data.
        synthetic_df (pd.DataFrame): The generated synthetic data.
        metadata (Dict[str, Any]): Data metadata.
        args (Dict[str, Any]): Script arguments.
    """
    print("\n--- Starting Fidelity Evaluation ---")

    save_dir = os.path.join(args['eval_dir'], args['dataset'], 'fidelity')
    os.makedirs(save_dir, exist_ok=True)

    # Ensure consistent column ordering
    all_cols = metadata['numerical_cols'] + metadata['categorical_cols']
    real_df = real_df[all_cols]
    synthetic_df = synthetic_df[all_cols]

    plot_marginal_distributions(real_df, synthetic_df, metadata, save_dir)
    plot_correlation_heatmap(real_df, synthetic_df, metadata, save_dir)

    print(f"Fidelity evaluation plots saved to {save_dir}")
    print("--- Fidelity Evaluation Finished ---\n")

if __name__ == '__main__':
    # This is an example of how you might run this script.
    # The main execution will be handled by a master script.

    from eval.generator import generate_synthetic_data

    # Mock arguments
    mock_args = {
        'dataset': 'breast_cancer',
        'output_dir': 'outputs',
        'eval_dir': 'eval_results',
        'device': 'cpu',
        # Add other necessary args for generator
        'latent_dim': 48,
        'gnn_out_dim': 48,
        'diffusion_timesteps': 150,
    }

    # 1. Load real data
    real_train_df, _, _, metadata = load_and_preprocess_data(mock_args['dataset'])

    # 2. Generate synthetic data
    # In a real run, this would be done once and saved
    synthetic_df = generate_synthetic_data(mock_args, num_samples=len(real_train_df))

    # 3. Run evaluation
    evaluate_fidelity(real_train_df, synthetic_df, metadata, mock_args)
