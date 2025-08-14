"""
Training script for the Tabular VAE.
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, Dataset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

import os
import pickle
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data.datasets import load_and_preprocess_data
from models.vae import TabularVAE
from typing import Dict, Any

class TabularDataset(Dataset):
    """Custom PyTorch Dataset for tabular data."""
    def __init__(self, data: pd.DataFrame, metadata: Dict[str, Any], scaler: StandardScaler, encoder: OneHotEncoder):
        self.metadata = metadata
        self.encoder = encoder # Save encoder for use in __getitem__

        # Separate numerical and categorical data
        self.numerical_data = data[metadata['numerical_cols']].values.astype(np.float32)
        self.categorical_data = data[metadata['categorical_cols']].values

        # Apply scaling and encoding
        self.numerical_data_scaled = scaler.transform(self.numerical_data)
        self.categorical_data_encoded = encoder.transform(self.categorical_data).astype(np.float32)

        # Concatenated input for the VAE
        self.concat_data = np.concatenate([self.numerical_data_scaled, self.categorical_data_encoded], axis=1)

    def __len__(self):
        return len(self.concat_data)

    def __getitem__(self, idx):
        # The VAE Lightning module expects a dictionary
        batch = {
            'x_concat': torch.tensor(self.concat_data[idx], dtype=torch.float32),
            'x_numerical': torch.tensor(self.numerical_data_scaled[idx], dtype=torch.float32)
        }
        # Add original categorical indices for loss calculation
        # These are not one-hot encoded, but the integer representation
        cat_labels = self.categorical_data[idx]
        for i, col_name in enumerate(self.metadata['categorical_cols']):
            # Find the category index from the fitted encoder
            cat_value = cat_labels[i]
            cat_idx = np.where(self.encoder.categories_[i] == cat_value)[0][0]
            batch[f'x_categorical_{i}'] = torch.tensor(cat_idx, dtype=torch.long)

        return batch

def get_data_loaders(dataset_name: str, batch_size: int = 64):
    """Builds and returns data loaders and preprocessing objects."""
    train_df, val_df, _, metadata = load_and_preprocess_data(dataset_name)

    # Fit preprocessors ONLY on training data
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    scaler.fit(train_df[metadata['numerical_cols']])
    encoder.fit(train_df[metadata['categorical_cols']])

    # Create datasets
    train_dataset = TabularDataset(train_df, metadata, scaler, encoder)
    val_dataset = TabularDataset(val_df, metadata, scaler, encoder)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, metadata, scaler, encoder

def train_vae(args: Dict[str, Any]):
    """
    Main function to orchestrate the VAE training pipeline.

    Args:
        args (Dict[str, Any]): A dictionary of arguments and hyperparameters.
    """
    print("--- Starting VAE Training ---")

    # Setup output directory
    output_dir = os.path.join(args['output_dir'], 'vae', args['dataset'])
    os.makedirs(output_dir, exist_ok=True)

    # Get data loaders
    train_loader, val_loader, metadata, scaler, encoder = get_data_loaders(
        args['dataset'], args['batch_size']
    )

    # Save preprocessors
    with open(os.path.join(output_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    with open(os.path.join(output_dir, 'encoder.pkl'), 'wb') as f:
        pickle.dump(encoder, f)
    print(f"Preprocessors saved to {output_dir}")

    # Model Initialization
    input_dim = train_loader.dataset.concat_data.shape[1]
    category_dims = [len(cats) for cats in encoder.categories_]

    model = TabularVAE(
        input_dim=input_dim,
        numerical_col_indices=list(range(len(metadata['numerical_cols']))),
        categorical_col_indices=list(range(len(metadata['numerical_cols']), input_dim)),
        category_dims=category_dims,
        latent_dim=args['latent_dim'],
        hidden_dim=args['hidden_dim'],
        beta=args['beta'],
        learning_rate=args['lr']
    )

    # Trainer Setup
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir,
        filename='best_model',
        monitor='val_loss',
        mode='min',
        save_top_k=1
    )
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=10,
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
    print("Training VAE model...")
    trainer.fit(model, train_loader, val_loader)
    print("Training complete.")

    # --- Post-Training: Generate and save latent embeddings ---
    print("Generating latent embeddings for the training set...")
    # Load the best model
    best_model_path = checkpoint_callback.best_model_path
    trained_model = TabularVAE.load_from_checkpoint(best_model_path).to(args.get('device', 'cpu'))
    trained_model.eval()

    # We need the full training data to generate all latents
    full_train_dataset = train_loader.dataset
    full_train_loader = DataLoader(full_train_dataset, batch_size=args['batch_size'], shuffle=False)

    all_latents = []
    with torch.no_grad():
        for batch in full_train_loader:
            x_concat = batch['x_concat'].to(trained_model.device)
            mu, _ = trained_model.encode(x_concat)
            all_latents.append(mu.cpu())

    train_latents = torch.cat(all_latents, dim=0)

    # Save latents
    latents_path = os.path.join(output_dir, 'train_latents.pt')
    torch.save(train_latents, latents_path)
    print(f"Training set latents saved to {latents_path}")

    print("--- VAE Training Finished ---")
