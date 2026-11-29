
import torch
import torch.nn as nn


class TemporalResidualHybrid(nn.Module):
    """
    TemporalResidual-Hybrid

    Mimari:
    Temporal CNN + BiGRU + Attention

    Sınıflandırma:
    Model 32 boyutlu özellik temsili üretir.
    Bu temsil daha sonra LightGBM'e aktarılır.
    """

    def __init__(
        self,
        input_features,
        cnn_channels=64,
        gru_hidden=64,
        representation_dim=32,
        dropout=0.3
    ):
        super().__init__()

        # ------------------------------------------
        # 1. TEMPORAL CNN
        # ------------------------------------------

        self.temporal_cnn = nn.Sequential(

            nn.Conv1d(
                in_channels=input_features,
                out_channels=cnn_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=cnn_channels,
                out_channels=cnn_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),

            nn.Dropout(dropout)
        )

        # ------------------------------------------
        # 2. BIDIRECTIONAL GRU
        # ------------------------------------------

        self.bigru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        # ------------------------------------------
        # 3. ATTENTION
        # ------------------------------------------

        self.attention = nn.MultiheadAttention(
            embed_dim=gru_hidden * 2,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )

        self.layer_norm = nn.LayerNorm(
            gru_hidden * 2
        )

        # ------------------------------------------
        # 4. FEATURE REPRESENTATION
        # ------------------------------------------

        self.feature_projection = nn.Sequential(

            nn.Linear(
                gru_hidden * 2,
                representation_dim
            ),

            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        """
        Girdi boyutu:
            (batch_size, sequence_length, input_features)

        Çıktı boyutu:
            (batch_size, representation_dim)
        """

        # CNN, kanal boyutunu ikinci eksende ister.
        x = x.transpose(1, 2)

        # (batch, cnn_channels, sequence_length)
        x = self.temporal_cnn(x)

        # GRU, zaman boyutunu ikinci eksende ister.
        x = x.transpose(1, 2)

        # (batch, sequence_length, gru_hidden * 2)
        gru_output, _ = self.bigru(x)

        # Self-attention.
        attention_output, _ = self.attention(
            gru_output,
            gru_output,
            gru_output
        )

        # Residual bağlantı ve normalizasyon.
        x = self.layer_norm(
            gru_output + attention_output
        )

        # Zaman adımlarının ortalaması.
        x = torch.mean(x, dim=1)

        # 32 boyutlu temsil.
        features = self.feature_projection(x)

        return features


# ----------------------------------------------
# MODEL TESTİ
# ----------------------------------------------

if __name__ == "__main__":

    INPUT_FEATURES = 130

    model = TemporalResidualHybrid(
        input_features=INPUT_FEATURES
    )

    dummy_input = torch.randn(
        8,
        5,
        INPUT_FEATURES
    )

    with torch.no_grad():

        output = model(dummy_input)

    print("Model başarıyla oluşturuldu.")
    print("Girdi boyutu:", dummy_input.shape)
    print("Çıktı boyutu:", output.shape)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        "Toplam parametre sayısı:",
        total_parameters
    )

    assert output.shape == (8, 32)

    print("Model boyut testi başarılı.")
