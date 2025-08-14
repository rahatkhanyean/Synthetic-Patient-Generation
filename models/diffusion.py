"""
Conditional 1D Diffusion Model for generating VAE latents.
The model is conditioned on GNN embeddings.
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F
from typing import Optional

# --- Helper Functions ---

def cosine_beta_schedule(timesteps, s=0.008):
    """
    Cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)

class SinusoidalPositionEmbeddings(nn.Module):
    """ Sinusoidal time embeddings for diffusion models. """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = torch.log(torch.tensor(10000.0, device=device)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# --- MLP Denoiser Model ---

class MLPDenoiser(nn.Module):
    """ Simple MLP-based denoiser for diffusion. """
    def __init__(self, latent_dim: int, cond_dim: int, time_embed_dim: int = 32):
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.Mish(),
            nn.Linear(time_embed_dim * 4, time_embed_dim),
        )

        input_dim = latent_dim + time_embed_dim + cond_dim

        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, latent_dim)
        )

    def forward(self, x, t, cond):
        t_embed = self.time_mlp(t)
        x_in = torch.cat([x, t_embed, cond], dim=1)
        return self.model(x_in)

# --- Lightning Module ---

class LatentDiffusionModel(pl.LightningModule):
    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        timesteps: int = 150,
        learning_rate: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.denoiser = MLPDenoiser(latent_dim, cond_dim)
        self.learning_rate = learning_rate
        self.timesteps = timesteps

        # --- Diffusion Schedule ---
        betas = cosine_beta_schedule(timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))

    def q_sample(self, x_start, t, noise=None):
        """ Forward diffusion process: q(x_t | x_0) """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def training_step(self, batch, batch_idx):
        x_start = batch['vae_latent']
        cond = batch['gnn_embedding']

        t = torch.randint(0, self.timesteps, (x_start.shape[0],), device=self.device).long()
        noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.denoiser(x_noisy, t, cond)

        loss = F.mse_loss(predicted_noise, noise)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x_start = batch['vae_latent']
        cond = batch['gnn_embedding']

        t = torch.randint(0, self.timesteps, (x_start.shape[0],), device=self.device).long()
        noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.denoiser(x_noisy, t, cond)

        loss = F.mse_loss(predicted_noise, noise)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    @torch.no_grad()
    def p_sample(self, x, t, t_index, cond):
        """ Single step of the reverse diffusion process: p(x_{t-1} | x_t) """
        betas_t = self.betas[t_index]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t_index]
        sqrt_recip_alphas_t = torch.sqrt(1.0 / (1.0 - betas_t))

        predicted_noise = self.denoiser(x, t, cond)

        model_mean = sqrt_recip_alphas_t * (x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = (1. - self.alphas_cumprod[t_index - 1]) / (1. - self.alphas_cumprod[t_index]) * betas_t
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, num_samples: int, cond: torch.Tensor):
        """
        Full sampling loop from T to 0.

        Args:
            num_samples (int): Number of samples to generate.
            cond (torch.Tensor): Conditioning GNN embeddings. Shape (num_samples, cond_dim).
        """
        self.denoiser.eval()
        device = self.device
        shape = (num_samples, self.hparams.latent_dim)

        img = torch.randn(shape, device=device)
        imgs = []

        for i in reversed(range(0, self.timesteps)):
            t = torch.full((num_samples,), i, device=device, dtype=torch.long)
            img = self.p_sample(img, t, i, cond)
            imgs.append(img.cpu())

        return imgs[-1]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.denoiser.parameters(), lr=self.learning_rate)
        return optimizer
