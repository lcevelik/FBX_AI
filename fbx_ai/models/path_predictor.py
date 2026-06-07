"""
Camera Path Predictor — LSTM/TCN model for camera motion prediction.

Feed first N frames → generate next M frames.
"""

import torch
import torch.nn as nn


class CameraPathPredictor(nn.Module):
    """
    LSTM Encoder-Decoder for camera path prediction.
    
    Input: (batch, sequence_length, 11) features
    Output: (batch, target_length, 11) predicted features
    
    Features: [vel_x, vel_y, vel_z, ang_x, ang_y, ang_z,
               qw, qx, qy, qz, fov_delta]
    """
    
    def __init__(
        self,
        input_size: int = 11,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        
        # Decoder
        self.decoder = nn.LSTM(
            hidden_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        
        # Output projection
        self.fc = nn.Linear(hidden_size, input_size)
    
    def forward(self, src: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        Predict camera path from input sequence.
        
        Args:
            src: (batch, src_len, 11) input features
            target_len: Number of frames to predict
        
        Returns:
            (batch, target_len, 11) predicted features
        """
        # Encode input sequence
        _, (hidden, cell) = self.encoder(src)
        
        # Decode future frames autoregressively
        decoder_input = src[:, -1:, :]  # Last frame as seed
        outputs = []
        
        for _ in range(target_len):
            out, (hidden, cell) = self.decoder(decoder_input, (hidden, cell))
            pred = self.fc(out)
            outputs.append(pred)
            decoder_input = pred  # Feed prediction back
        
        return torch.cat(outputs, dim=1)


class TemporalConvPredictor(nn.Module):
    """
    Temporal Convolutional Network (TCN) alternative to LSTM.
    
    Better for long-range dependencies, faster training.
    """
    
    def __init__(
        self,
        input_size: int = 11,
        hidden_size: int = 64,
        num_layers: int = 4,
        kernel_size: int = 3,
    ):
        super().__init__()
        
        layers = []
        in_channels = input_size
        
        for i in range(num_layers):
            out_channels = hidden_size if i < num_layers - 1 else input_size
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
            ])
            in_channels = out_channels
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, src: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        Predict camera path using temporal convolutions.
        
        Args:
            src: (batch, src_len, 11) input features
            target_len: Number of frames to predict
        
        Returns:
            (batch, target_len, 11) predicted features
        """
        # Conv1d expects (batch, channels, length)
        x = src.transpose(1, 2)
        out = self.network(x)
        out = out.transpose(1, 2)
        
        # Take last target_len frames as prediction
        return out[:, -target_len:, :]
