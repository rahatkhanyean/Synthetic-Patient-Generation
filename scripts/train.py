"""
Main CLI for training and evaluating the synthetic data generation pipeline.
"""
import sys
import os
import argparse
import torch
from typing import Dict, Any

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trainers.train_vae import train_vae
from trainers.train_gnn import train_gnn
from trainers.train_diffusion import train_diffusion
from eval.generator import generate_synthetic_data
from eval.fidelity import evaluate_fidelity
from eval.utility import evaluate_utility_tstr
from eval.privacy import evaluate_privacy
from data.datasets import load_and_preprocess_data

def main(args: Dict[str, Any]):
    """Main execution function based on parsed arguments."""

    stage = args['stage']

    if stage == 'all' or stage == 'vae':
        train_vae(args)

    if stage == 'all' or stage == 'gnn':
        train_gnn(args)

    if stage == 'all' or stage == 'diffusion':
        train_diffusion(args)

    if stage == 'all' or stage == 'eval':
        print("\n" + "="*30)
        print(" " * 8 + "EVALUATION")
        print("="*30 + "\n")

        # Load real data for evaluation
        real_train_df, _, real_test_df, metadata = load_and_preprocess_data(args['dataset'])

        # Generate synthetic data
        num_samples = len(real_train_df)
        synthetic_df = generate_synthetic_data(args, num_samples)

        # Run evaluations
        evaluate_fidelity(real_train_df, synthetic_df, metadata, args)
        evaluate_utility_tstr(real_train_df, real_test_df, synthetic_df, metadata, args)
        evaluate_privacy(real_train_df, synthetic_df, metadata, args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="TabGraphSyn - Synthetic Data Generation Pipeline")

    # --- Stage and Dataset ---
    parser.add_argument('--stage', type=str, required=True,
                        choices=['vae', 'gnn', 'diffusion', 'eval', 'all'],
                        help="Pipeline stage to run.")
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['breast_cancer', 'actg', 'smoke_test'],
                        help="Dataset to use.")

    # --- Training Hyperparameters ---
    parser.add_argument('--epochs', type=int, default=50, help="Number of training epochs.")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size for training.")
    parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate.")
    parser.add_argument('--grad_accum', type=int, default=2, help="Gradient accumulation steps.")

    # --- Model Hyperparameters ---
    parser.add_argument('--latent_dim', type=int, default=48, help="VAE latent dimension.")
    parser.add_argument('--hidden_dim', type=int, default=128, help="VAE hidden layer dimension.")
    parser.add_argument('--beta', type=float, default=1.0, help="Beta parameter for VAE KL loss.")
    parser.add_argument('--k_neighbors', type=int, default=10, help="Number of neighbors for KNN graph.")
    parser.add_argument('--gnn_hidden_dim', type=int, default=64, help="GNN hidden layer dimension.")
    parser.add_argument('--gnn_out_dim', type=int, default=48, help="GNN output embedding dimension.")
    parser.add_argument('--diffusion_timesteps', type=int, default=150, help="Number of timesteps for diffusion model.")

    # --- Directories and Device ---
    parser.add_argument('--output_dir', type=str, default='outputs', help="Directory to save models and artifacts.")
    parser.add_argument('--eval_dir', type=str, default='eval_results', help="Directory to save evaluation results.")
    parser.add_argument('--device', type=str, default='auto', help="Device to use ('cpu', 'cuda', 'auto').")

    args = vars(parser.parse_args())

    # Simple device handling
    if args['device'] == 'auto':
        args['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Running on device: {args['device']}")

    main(args)
