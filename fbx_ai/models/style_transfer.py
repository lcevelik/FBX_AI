"""
Motion Style Transfer — 1D Convolutional Autoencoder for camera style transfer.

"Make this robotic move look handheld"
"""

import torch
import torch.nn as nn


class MotionStyleAutoencoder(nn.Module):
    """
    1D Convolutional Autoencoder for camera motion style transfer.
    
    Encoder: Compress motion sequence to latent style vector
    Decoder: Reconstruct motion with target style
    
    Usage:
        - Train on pairs of (robotic, handheld) motions
        - Encode robotic motion → latent → decode with handheld style
    """
    
    def __init__(
        self,
        input_size: int = 11,
        latent_dim: int = 32,
        seq_len: int = 300,  # Expected sequence length
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        
        # Encoder: (batch, seq_len, features) → (batch, latent_dim)
        self.encoder = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, latent_dim),
        )
        
        # Decoder: (batch, latent_dim) → (batch, seq_len, features)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.Unflatten(1, (256, 1)),
            nn.Upsample(scale_factor=seq_len // 4),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64, input_size, kernel_size=3, padding=1),
        )
    
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode and decode motion sequence.
        
        Args:
            x: (batch, seq_len, features) input motion
        
        Returns:
            reconstructed: (batch, seq_len, features) reconstructed motion
            latent: (batch, latent_dim) latent style vector
        """
        # Conv1d expects (batch, channels, length)
        x_conv = x.transpose(1, 2)
        
        latent = self.encoder(x_conv)
        reconstructed = self.decoder(latent)
        
        # Transpose back to (batch, seq_len, features)
        reconstructed = reconstructed.transpose(1, 2)
        
        return reconstructed, latent
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode motion to latent style vector."""
        x_conv = x.transpose(1, 2)
        return self.encoder(x_conv)
    
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to motion sequence."""
        reconstructed = self.decoder(latent)
        return reconstructed.transpose(1, 2)


class MotionDiffusionModel(nn.Module):
    """
    Denoising Diffusion Probabilistic Model (DDPM) for motion style transfer.
    
    More expressive than autoencoder, better for complex style transformations.
    """
    
    def __init__(
        self,
        input_size: int = 11,
        hidden_size: int = 128,
        num_timesteps: int = 1000,
    ):
        super().__init__()
        
        self.num_timesteps = num_timesteps
        
        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        # Denoising network (simplified 1D U-Net)
        self.down1 = nn.Conv1d(input_size, hidden_size, 3, padding=1)
        self.down2 = nn.Conv1d(hidden_size, hidden_size * 2, 3, padding=1)
        self.mid = nn.Conv1d(hidden_size * 2, hidden_size * 2, 3, padding=1)
        self.up2 = nn.Conv1d(hidden_size * 2, hidden_size, 3, padding=1)
        self.up1 = nn.Conv1d(hidden_size, input_size, 3, padding=1)
        
        self.pool = nn.MaxPool1d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Predict noise in noisy motion sequence.
        
        Args:
            x: (batch, seq_len, features) noisy motion
            t: (batch, 1) timestep
        
        Returns:
            (batch, seq_len, features) predicted noise
        """
        # Time embedding
        t_emb = self.time_embed(t.float())
        t_emb = t_emb.unsqueeze(-1)  # (batch, hidden, 1)
        
        # Conv1d expects (batch, channels, length)
        x = x.transpose(1, 2)
        
        # Downsample
        h1 = self.relu(self.down1(x))
        h2 = self.relu(self.down2(self.pool(h1)))
        
        # Mid
        h_mid = self.relu(self.mid(h2)) + t_emb
        
        # Upsample
        h_up2 = self.relu(self.up2(self.upsample(h_mid)))
        h_up1 = self.up1(self.upsample(h_up2)[:, :, :h1.shape[2]])
        
        return h_up1.transpose(1, 2)
