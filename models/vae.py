"""
Tabular Variational Autoencoder (VAE) model using PyTorch and PyTorch Lightning.
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F
from typing import List, Dict, Any, Tuple

class TabularVAE(pl.LightningModule):
    """
    A Variational Autoencoder for tabular data, handling mixed data types
    (numerical and categorical).

    Args:
        input_dim (int): Total dimension of the input after one-hot encoding.
        numerical_col_indices (List[int]): Column indices for numerical features.
        categorical_col_indices (List[int]): Column indices for categorical features.
        category_dims (List[int]): Number of unique categories for each categorical feature.
        latent_dim (int): Dimension of the latent space.
        hidden_dim (int): Dimension of the hidden layers in encoder/decoder.
        beta (float): Weight for the KL divergence term in the loss.
        learning_rate (float): Learning rate for the optimizer.
    """
    def __init__(
        self,
        input_dim: int,
        numerical_col_indices: List[int],
        categorical_col_indices: List[int],
        category_dims: List[int],
        latent_dim: int = 48,
        hidden_dim: int = 128,
        beta: float = 1.0,
        learning_rate: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Dimensions
        self.input_dim = input_dim
        self.numerical_col_indices = numerical_col_indices
        self.categorical_col_indices = categorical_col_indices
        self.num_numerical_cols = len(numerical_col_indices)
        self.category_dims = category_dims
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.beta = beta
        self.learning_rate = learning_rate

        # --- Encoder ---
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # --- Decoder ---
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
        )
        # Output heads for reconstruction
        self.fc_recon_numerical = nn.Linear(hidden_dim, self.num_numerical_cols)

        # Create a separate output head for each categorical feature
        self.fc_recon_categorical_heads = nn.ModuleList(
            [nn.Linear(hidden_dim, dim) for dim in category_dims]
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes input to latent space parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick to sample from N(mu, var)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Decodes latent vector to reconstructed data."""
        h = self.decoder(z)
        recon_numerical = self.fc_recon_numerical(h)
        recon_categorical = [head(h) for head in self.fc_recon_categorical_heads]
        return recon_numerical, recon_categorical

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """Full forward pass of the VAE."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_numerical, recon_categorical = self.decode(z)

        return {
            "recon_numerical": recon_numerical,
            "recon_categorical": recon_categorical,
            "mu": mu,
            "logvar": logvar,
        }

    def _calculate_loss(
        self,
        x_numerical: torch.Tensor,
        x_categorical_indices: List[torch.Tensor],
        outputs: Dict[str, Any]
    ) -> torch.Tensor:
        """Calculates the VAE loss (reconstruction + KL divergence)."""
        # Reconstruction Loss
        recon_loss_numerical = F.mse_loss(outputs["recon_numerical"], x_numerical)

        recon_loss_categorical = 0.0
        for i, recon_cat_logits in enumerate(outputs["recon_categorical"]):
            # Target should be class indices, ensure it's Long type
            target_cat = x_categorical_indices[i].long()
            recon_loss_categorical += F.cross_entropy(recon_cat_logits, target_cat)

        recon_loss = recon_loss_numerical + recon_loss_categorical

        # KL Divergence
        kld_loss = -0.5 * torch.sum(1 + outputs["logvar"] - outputs["mu"].pow(2) - outputs["logvar"].exp())
        kld_loss = kld_loss / x_numerical.size(0) # Normalize by batch size

        # Total Loss
        total_loss = recon_loss + self.beta * kld_loss

        self.log_dict({
            "loss/recon_numerical": recon_loss_numerical,
            "loss/recon_categorical": recon_loss_categorical,
            "loss/kld": kld_loss,
            "loss/total": total_loss
        }, prog_bar=True)

        return total_loss

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        x_concat = batch["x_concat"]
        x_numerical = batch["x_numerical"]
        x_categorical_indices = [batch[f"x_categorical_{i}"] for i in range(len(self.category_dims))]

        outputs = self.forward(x_concat)
        loss = self._calculate_loss(x_numerical, x_categorical_indices, outputs)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        x_concat = batch["x_concat"]
        x_numerical = batch["x_numerical"]
        x_categorical_indices = [batch[f"x_categorical_{i}"] for i in range(len(self.category_dims))]

        outputs = self.forward(x_concat)
        loss = self._calculate_loss(x_numerical, x_categorical_indices, outputs)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        return optimizer
