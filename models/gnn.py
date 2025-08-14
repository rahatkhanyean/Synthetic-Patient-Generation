"""
GraphSAGE model for learning relational embeddings from VAE latents,
using PyTorch Geometric and PyTorch Lightning.
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv
from typing import Optional

class GraphSAGEModel(pl.LightningModule):
    """
    A 2-layer GraphSAGE model to learn node embeddings from a graph of
    VAE latents.

    The model is trained in an unsupervised manner to reconstruct the input
    node features (the VAE latents), encouraging the embeddings to capture
    local graph structure.

    Args:
        in_channels (int): Dimensionality of the input features (VAE latent dim).
        hidden_channels (int): Dimensionality of the hidden layer.
        out_channels (int): Dimensionality of the output embeddings. If None,
                           defaults to hidden_channels.
        dropout (float): Dropout rate.
        learning_rate (float): Learning rate for the optimizer.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: Optional[int] = None,
        dropout: float = 0.5,
        learning_rate: float = 1e-3,
    ):
        super().__init__()
        if out_channels is None:
            out_channels = hidden_channels
        self.save_hyperparameters()

        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.learning_rate = learning_rate

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the GraphSAGE layers.

        Args:
            x (torch.Tensor): Input node features.
            edge_index (torch.Tensor): Graph connectivity in COO format.

        Returns:
            torch.Tensor: Output node embeddings.
        """
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.conv2(h, edge_index)
        return h

    def training_step(self, batch, batch_idx):
        """
        Performs a single training step. The batch is a PyG Batch object
        from a NeighborLoader.
        """
        # The NeighborLoader batch contains the full input features `x` and
        # the sampled `edge_index` for the minibatch.
        # The model's output `out` will have shape [batch_size, out_channels].
        # We need to compare it against the original features of the nodes
        # in the batch.
        out = self.forward(batch.x, batch.edge_index)

        # The target is the original features of the seed nodes in the batch.
        # batch.x has features for all nodes in the computation graph (n-hop neighbors)
        # We only need the features for the target nodes of the batch, which is batch.x[:batch.batch_size]
        target = batch.x[:batch.batch_size]

        # The GNN's task is to produce embeddings that are "informed" by neighbors.
        # A simple and effective loss is to ensure the output embeddings can reconstruct
        # the original node features.
        loss = F.mse_loss(out, target)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch.batch_size)
        return loss

    def validation_step(self, batch, batch_idx):
        """
        Performs a single validation step.
        """
        out = self.forward(batch.x, batch.edge_index)
        target = batch.x[:batch.batch_size]
        loss = F.mse_loss(out, target)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, batch_size=batch.batch_size)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        return optimizer

    @torch.no_grad()
    def inference(self, data_loader, device):
        """
        Generate embeddings for all nodes in the graph using the trained model.
        This is done layer by layer to handle large graphs.

        Args:
            data_loader: A PyG NeighborLoader for the full graph.
            device: The device to run inference on.

        Returns:
            torch.Tensor: The final embeddings for all nodes.
        """
        self.eval()
        # In PyG 2.+, inference is simplified. We can just iterate through a loader.
        # For full-graph inference, we use the model's own inference method if available,
        # or we manually collect embeddings.

        all_embeddings = []
        for batch in data_loader:
            batch = batch.to(device)
            out = self.forward(batch.x, batch.edge_index)
            all_embeddings.append(out.cpu())

        return torch.cat(all_embeddings, dim=0)
