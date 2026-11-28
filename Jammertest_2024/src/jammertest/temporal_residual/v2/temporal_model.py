import torch
import torch.nn as nn


class TemporalResidualHybrid(nn.Module):
    """
    TemporalResidual-Hybrid

    Temporal CNN + BiGRU + Attention.
    Çıktı: 32 boyutlu özellik temsili.
    """

    def __init__(
        self,
        input_features=42,
        cnn_channels=64,
        gru_hidden=64,
        representation_dim=32,
        dropout=0.3
    ):
        super().__init__()

        self.temporal_cnn = nn.Sequential(
            nn.Conv1d(
                input_features,
                cnn_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),

            nn.Conv1d(
                cnn_channels,
                cnn_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),

            nn.Dropout(dropout)
        )

        self.bigru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=gru_hidden * 2,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )

        self.layer_norm = nn.LayerNorm(gru_hidden * 2)

        self.feature_projection = nn.Sequential(
            nn.Linear(gru_hidden * 2, representation_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        if x.ndim != 3:
            raise ValueError("Girdi (batch, zaman, özellik) biçiminde olmalıdır.")

        x = x.transpose(1, 2)
        x = self.temporal_cnn(x)
        x = x.transpose(1, 2)

        gru_output, _ = self.bigru(x)

        attention_output, _ = self.attention(
            gru_output,
            gru_output,
            gru_output
        )

        x = self.layer_norm(gru_output + attention_output)
        x = torch.mean(x, dim=1)

        return self.feature_projection(x)


if __name__ == "__main__":

    INPUT_FEATURES = 42

    model = TemporalResidualHybrid(
        input_features=INPUT_FEATURES
    )

    dummy_input = torch.randn(8, 5, INPUT_FEATURES)

    with torch.no_grad():
        output = model(dummy_input)

    print("Temporal model testi başarılı.")
    print("Girdi boyutu:", dummy_input.shape)
    print("Çıktı boyutu:", output.shape)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Toplam parametre:", total_parameters)

    assert output.shape == (8, 32)

    print("42 özellikli model doğrulandı.")
