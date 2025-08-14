"""
Training script for the GraphSAGE model.
"""
import os
import torch
import numpy as np
import pytorch_lightning as pl
from sklearn.neighbors import kneighbors_graph
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import from_scipy_sparse_matrix
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

from models.gnn import GraphSAGEModel
from typing import Dict, Any

def train_gnn(args: Dict[str, Any]):
    """
    Main function to orchestrate the GNN training pipeline.

    Args:
        args (Dict[str, Any]): A dictionary of arguments and hyperparameters.
    """
    print("--- Starting GNN Training ---")

    # --- Setup Directories ---
    vae_output_dir = os.path.join(args['output_dir'], 'vae', args['dataset'])
    gnn_output_dir = os.path.join(args['output_dir'], 'gnn', args['dataset'])
    os.makedirs(gnn_output_dir, exist_ok=True)

    # --- Load VAE Latents ---
    latents_path = os.path.join(vae_output_dir, 'train_latents.pt')
    if not os.path.exists(latents_path):
        raise FileNotFoundError(f"VAE latents not found at {latents_path}. Please run the VAE stage first.")

    train_latents = torch.load(latents_path, map_location='cpu')
    print(f"Loaded {train_latents.shape[0]} latent vectors from VAE stage.")

    # --- Build KNN Graph ---
    print(f"Building KNN graph with k={args['k_neighbors']}...")
    # kneighbors_graph runs on CPU
    adj_matrix = kneighbors_graph(
        train_latents,
        args['k_neighbors'],
        mode='connectivity',
        include_self=False
    )
    edge_index, _ = from_scipy_sparse_matrix(adj_matrix)
    print(f"Graph created with {edge_index.shape[1]} edges.")

    # --- Create PyG Data Object ---
    data = Data(x=train_latents, edge_index=edge_index)
    num_nodes = data.num_nodes

    # Create train/val node splits
    indices = np.arange(num_nodes)
    np.random.shuffle(indices)
    val_split_idx = int(num_nodes * 0.15) # 15% for validation

    val_indices = indices[:val_split_idx]
    train_indices = indices[val_split_idx:]

    data.train_mask = torch.tensor(train_indices, dtype=torch.long)
    data.val_mask = torch.tensor(val_indices, dtype=torch.long)

    # --- Create DataLoaders ---
    # NeighborLoader for mini-batch training
    train_loader = NeighborLoader(
        data,
        num_neighbors=[-1, -1],  # 2-hop neighborhood
        batch_size=args['batch_size'],
        input_nodes=data.train_mask,
        shuffle=True
    )
    val_loader = NeighborLoader(
        data,
        num_neighbors=[-1, -1],
        batch_size=args['batch_size'],
        input_nodes=data.val_mask
    )

    # --- Model Initialization ---
    model = GraphSAGEModel(
        in_channels=train_latents.shape[1],
        hidden_channels=args['gnn_hidden_dim'],
        out_channels=args['gnn_out_dim'],
        learning_rate=args['lr']
    )

    # --- Trainer Setup ---
    checkpoint_callback = ModelCheckpoint(
        dirpath=gnn_output_dir,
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
    print("Training GNN model...")
    trainer.fit(model, train_loader, val_loader)
    print("Training complete.")

    # --- Post-Training: Generate and save relational embeddings ---
    print("Generating relational embeddings for all nodes...")
    best_model_path = checkpoint_callback.best_model_path
    trained_model = GraphSAGEModel.load_from_checkpoint(best_model_path).to(args.get('device', 'cpu'))
    trained_model.eval()

    # Use a loader for the full graph for inference
    full_graph_loader = NeighborLoader(
        data,
        num_neighbors=[-1, -1],
        batch_size=args['batch_size'],
        input_nodes=None, # All nodes
        shuffle=False
    )

    all_embeddings = []
    with torch.no_grad():
        for batch in full_graph_loader:
            batch.to(trained_model.device)
            # The model's forward pass returns embeddings for the batch's seed nodes
            out = trained_model(batch.x, batch.edge_index)
            all_embeddings.append(out.cpu())

    # Reorder embeddings to match original node order
    num_nodes = data.num_nodes
    relational_embeddings = torch.zeros(num_nodes, args['gnn_out_dim'])

    # The NeighborLoader might not return nodes in order, so we need a mapping.
    # A simpler way is to just do a full-graph forward pass if memory allows.
    with torch.no_grad():
        relational_embeddings = trained_model.to('cpu')(data.x, data.edge_index)

    # Save embeddings
    embeddings_path = os.path.join(gnn_output_dir, 'relational_embeddings.pt')
    torch.save(relational_embeddings, embeddings_path)
    print(f"Relational embeddings saved to {embeddings_path}")

    print("--- GNN Training Finished ---")
