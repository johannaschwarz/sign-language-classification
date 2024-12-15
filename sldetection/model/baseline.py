from torch import nn


class BaselineTransformer(nn.Module):
    """
    Baseline model using a transformer encoder.

    :authors: Johanna Schwarz, Niklas Rousset
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
    ):
        """
        Initialize the model with the number of features and classes.

        :param num_features: Number of features in the input
        :param num_classes: Number of classes in the output
        """
        super().__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=num_features, nhead=5)

        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=6)
        self.linear = nn.Linear(num_features, num_classes)

    def forward(self, x):
        x = self.encoder(x).mean(dim=1)
        x = self.linear(x)
        return x
