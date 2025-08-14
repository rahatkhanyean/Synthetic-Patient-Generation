"""
Handles the generation of synthetic data using the trained pipeline.
"""
import os
import torch
import numpy as np
import pandas as pd
import pickle
from typing import Dict, Any

from models.vae import TabularVAE
from models.diffusion import LatentDiffusionModel

def generate_synthetic_data(args: Dict[str, Any], num_samples: int) -> pd.DataFrame:
    """
    Generates synthetic data by running the full trained pipeline.

    Args:
        args (Dict[str, Any]): Dictionary of arguments, including model paths.
        num_samples (int): The number of synthetic samples to generate.

    Returns:
        pd.DataFrame: A dataframe containing the generated synthetic data in the
                      original feature space.
    """
    print("--- Starting Synthetic Data Generation ---")
    device = args.get('device', 'cpu')

    # --- Load all necessary components ---
    vae_output_dir = os.path.join(args['output_dir'], 'vae', args['dataset'])
    gnn_output_dir = os.path.join(args['output_dir'], 'gnn', args['dataset'])
    diffusion_output_dir = os.path.join(args['output_dir'], 'diffusion', args['dataset'])

    # Load VAE
    vae_ckpt_path = os.path.join(vae_output_dir, 'best_model.ckpt')
    vae_model = TabularVAE.load_from_checkpoint(vae_ckpt_path, map_location=device)
    vae_model.eval()

    # Load Diffusion model
    diffusion_ckpt_path = os.path.join(diffusion_output_dir, 'best_model.ckpt')
    diffusion_model = LatentDiffusionModel.load_from_checkpoint(diffusion_ckpt_path, map_location=device)
    diffusion_model.eval()

    # Load GNN embeddings (for conditioning)
    gnn_embed_path = os.path.join(gnn_output_dir, 'relational_embeddings.pt')
    gnn_embeddings = torch.load(gnn_embed_path, map_location=device)

    # Load preprocessors
    with open(os.path.join(vae_output_dir, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(os.path.join(vae_output_dir, 'encoder.pkl'), 'rb') as f:
        encoder = pickle.load(f)

    print("All models and preprocessors loaded successfully.")

    # --- Generation Process ---

    # 1. Sample conditioning vectors
    # We sample from the existing GNN embeddings of the training data
    rand_indices = torch.randint(0, len(gnn_embeddings), (num_samples,))
    cond_vectors = gnn_embeddings[rand_indices].to(device)

    # 2. Generate synthetic latents with the diffusion model
    print(f"Generating {num_samples} synthetic latent vectors...")
    synthetic_latents = diffusion_model.sample(num_samples, cond_vectors)
    synthetic_latents = synthetic_latents.to(device)

    # 3. Decode latents with the VAE decoder
    print("Decoding latents into feature space...")
    recon_numerical, recon_categorical_logits = vae_model.decode(synthetic_latents)

    # --- Inverse Transform to Original Space ---

    # Inverse transform numerical data
    synthetic_numerical = scaler.inverse_transform(recon_numerical.cpu().numpy())

    # Inverse transform categorical data
    synthetic_categorical_list = []
    for i, logits in enumerate(recon_categorical_logits):
        cat_indices = torch.argmax(logits, dim=1).cpu().numpy().reshape(-1, 1)
        synthetic_categorical_list.append(cat_indices)

    # Handle case with no categorical features
    if len(synthetic_categorical_list) > 0:
        synthetic_categorical_indices = np.hstack(synthetic_categorical_list)
        synthetic_categorical = encoder.inverse_transform(synthetic_categorical_indices)

        # Create DataFrame
        cat_cols = vae_model.hparams.get('categorical_cols_names', [f'cat_{i}' for i in range(len(encoder.categories_))])
        synthetic_df_cat = pd.DataFrame(synthetic_categorical, columns=cat_cols)
    else:
        synthetic_df_cat = pd.DataFrame()


    num_cols = vae_model.hparams.get('numerical_cols_names', [f'num_{i}' for i in range(synthetic_numerical.shape[1])])
    synthetic_df_num = pd.DataFrame(synthetic_numerical, columns=num_cols)

    synthetic_df = pd.concat([synthetic_df_num, synthetic_df_cat], axis=1)

    print("--- Synthetic Data Generation Finished ---")
    return synthetic_df
