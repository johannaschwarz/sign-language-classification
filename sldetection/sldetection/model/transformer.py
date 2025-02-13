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


class Transformer(nn.Module):
    """
    Model with PE using a transformer.

    :authors: Johanna Schwarz, Niklas Rousset
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        num_heads: int = 8,
    ):
        """
        Initializes the model with the number of features and classes.

        :param num_features: Number of features in the input
        :param num_classes: Number of classes in the output
        :param num_heads: Number of attention heads
        """
        super().__init__()
        self.in_features = num_features
        self.num_heads = num_heads

        self.positional_encoding = PositionalEncoding(num_features)
        self.class_query = nn.Parameter(torch.rand(1, num_features))

        self.transformer = nn.Transformer(
            d_model=num_features,
            nhead=num_heads,
            num_encoder_layers=6,
            num_decoder_layers=6,
            batch_first=True,
        )

        self.linear = nn.Linear(num_features, num_classes)

    def to(self, device):
        self = super().to(device)
        self.positional_encoding = self.positional_encoding.to(device)
        return self

    def forward(self, x, mask):
        class_query_repeated = self.class_query.repeat(
            x.shape[0], 1
        ).float()  # create a copy of the query in batch size
        class_query_repeated = class_query_repeated.unsqueeze(1)

        x = self.positional_encoding(x)
        x = self.transformer(
            x,
            class_query_repeated,
            src_key_padding_mask=mask,
        )
        x = x.mean(dim=1)
        x = self.linear(x)
        return x
