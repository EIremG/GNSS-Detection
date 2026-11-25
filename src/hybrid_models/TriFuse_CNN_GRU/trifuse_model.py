
import torch
import torch.nn as nn


class TriFuseCNNGRU(nn.Module):

    def __init__(
        self,
        input_features=61,
        cnn_channels=32,
        gru_hidden=32,
        fusion_dim=32,
        dropout=0.3
    ):
        super().__init__()

        # CNN: Özellikler arasındaki yerel örüntüler
        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=input_features,
                out_channels=cnn_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.Conv1d(
                in_channels=cnn_channels,
                out_channels=fusion_dim,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU()
        )

        # GRU: Zamansal ilişkiler
        self.gru = nn.GRU(
            input_size=input_features,
            hidden_size=gru_hidden,
            batch_first=True,
            bidirectional=False
        )

        # CNN ve GRU temsillerini aynı boyuta getir
        self.cnn_projection = nn.Linear(
            fusion_dim, fusion_dim
        )

        self.gru_projection = nn.Linear(
            gru_hidden, fusion_dim
        )

        # Cross-Attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # x: (batch, time, features)

        # CNN
        cnn_input = x.transpose(1, 2)
        cnn_features = self.cnn(cnn_input)
        cnn_features = cnn_features.transpose(1, 2)

        # GRU
        gru_features, _ = self.gru(x)

        # Projection
        cnn_features = self.cnn_projection(cnn_features)
        gru_features = self.gru_projection(gru_features)

        # Cross-Attention
        attended_features, _ = self.cross_attention(
            query=cnn_features,
            key=gru_features,
            value=gru_features
        )

        fused = self.norm(
            cnn_features + attended_features
        )

        fused = self.dropout(fused)

        # Zaman boyutunda ortalama
        representation = fused.mean(dim=1)

        return representation
