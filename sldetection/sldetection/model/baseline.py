import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(1)

    def to(self, device):
        self = super().to(device)
        self.pe = self.pe.to(device)
        return self

    def forward(self, x):
        """
        Add positional encoding to the input tensor.

        :param x: Input tensor of shape (batch_size, seq_length, d_model)
        """
        return x + self.pe[: x.size(0), :, :]


class BaselineTransformer(nn.Module):
    """
    Baseline model using a transformer encoder.

    :authors: Johanna Schwarz, Niklas Rousset
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        d_model: int = 400,
    ):
        """
        Initializes the model with the number of features and classes.

        :param num_features: Number of features in the input
        :param d_model: Dimension of the model
        :param num_classes: Number of classes in the output
        """
        super().__init__()
        self.in_features = num_features

        self.input_layer = nn.Linear(num_features, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, batch_first=True
        )

        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=6)
        self.linear = nn.Linear(d_model, num_classes)

    def to(self, device):
        self = super().to(device)
        self.positional_encoding = self.positional_encoding.to(device)
        return self

    def forward(self, x):
        x = self.input_layer(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)
        x = x.mean(dim=1)
        x = self.linear(x)
        return x
