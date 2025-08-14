"""
Training script for the Latent Diffusion Model.
"""
import os
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset, random_split
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

from models.diffusion import LatentDiffusionModel
from typing import Dict, Any

def train_diffusion(args: Dict[str, Any]):
    """
    Main function to orchestrate the Diffusion model training pipeline.

    Args:
        args (Dict[str, Any]): A dictionary of arguments and hyperparameters.
    """
    print("--- Starting Diffusion Model Training ---")

    # --- Setup Directories ---
    vae_output_dir = os.path.join(args['output_dir'], 'vae', args['dataset'])
    gnn_output_dir = os.path.join(args['output_dir'], 'gnn', args['dataset'])
    diffusion_output_dir = os.path.join(args['output_dir'], 'diffusion', args['dataset'])
    os.makedirs(diffusion_output_dir, exist_ok=True)

    # --- Load Inputs from Previous Stages ---
    latents_path = os.path.join(vae_output_dir, 'train_latents.pt')
    gnn_embed_path = os.path.join(gnn_output_dir, 'relational_embeddings.pt')

    if not os.path.exists(latents_path):
        raise FileNotFoundError(f"VAE latents not found at {latents_path}. Run VAE stage.")
    if not os.path.exists(gnn_embed_path):
        raise FileNotFoundError(f"GNN embeddings not found at {gnn_embed_path}. Run GNN stage.")

    vae_latents = torch.load(latents_path, map_location='cpu')
    gnn_embeddings = torch.load(gnn_embed_path, map_location='cpu')

    print(f"Loaded {vae_latents.shape[0]} VAE latents and {gnn_embeddings.shape[0]} GNN embeddings.")
    assert vae_latents.shape[0] == gnn_embeddings.shape[0], "Mismatch in number of samples between VAE and GNN stages."

    # --- Create Dataset and DataLoaders ---
    dataset = TensorDataset(vae_latents, gnn_embeddings)

    # Simple train/val split
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args['batch_size'],
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args['batch_size'],
        shuffle=False,
        num_workers=4
    )

    # --- Model Initialization ---
    model = LatentDiffusionModel(
        latent_dim=vae_latents.shape[1],
        cond_dim=gnn_embeddings.shape[1],
        timesteps=args['diffusion_timesteps'],
        learning_rate=args['lr']
    )

    # --- Trainer Setup ---
    checkpoint_callback = ModelCheckpoint(
        dirpath=diffusion_output_dir,
        filename='best_model',
        monitor='val_loss',
        mode='min',
        save_top_k=1
    )
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=15, # Diffusion can take longer to converge
        verbose=True,
        mode='min'
    )

    trainer = pl.Trainer(
        max_epochs=args['epochs'],
        accelerator='auto',
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=True,
        accumulate_grad_batches=args['grad_accum']
    )

    # --- Training ---
    # The diffusion model expects a dictionary batch
    class DictWrapper(torch.utils.data.Dataset):
        def __init__(self, dataset):
            self.dataset = dataset
        def __len__(self):
            return len(self.dataset)
        def __getitem__(self, idx):
            vae_latent, gnn_embedding = self.dataset[idx]
            return {'vae_latent': vae_latent, 'gnn_embedding': gnn_embedding}

    print("Training Diffusion model...")
    trainer.fit(
        model,
        DataLoader(DictWrapper(train_dataset), batch_size=args['batch_size'], shuffle=True, num_workers=4),
        DataLoader(DictWrapper(val_dataset), batch_size=args['batch_size'], shuffle=False, num_workers=4)
    )
    print("Training complete.")

    best_model_path = checkpoint_callback.best_model_path
    print(f"Best diffusion model saved to {best_model_path}")

    print("--- Diffusion Model Training Finished ---")
