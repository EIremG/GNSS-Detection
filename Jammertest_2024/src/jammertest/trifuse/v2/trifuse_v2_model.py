import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):
    """Independent temporal encoder for one data modality."""

    def __init__(self, input_features, hidden_dim=64, dropout=0.3):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(input_features, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU()
        )

        self.gru = nn.GRU(
            input_size=input_features,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.cnn_projection = nn.Linear(hidden_dim, hidden_dim)
        self.gru_projection = nn.Linear(hidden_dim, hidden_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        cnn_features = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        gru_features, _ = self.gru(x)

        cnn_features = self.cnn_projection(cnn_features)
        gru_features = self.gru_projection(gru_features)

        attended, _ = self.attention(
            query=cnn_features,
            key=gru_features,
            value=gru_features
        )

        return self.dropout(
            self.norm(cnn_features + attended)
        )


class TriFuseV2(nn.Module):
    """
    Three-component multimodal architecture:
      1. MON-RF temporal branch
      2. NAV-PVT temporal branch
      3. Cross-modal temporal-consistency branch
    """

    def __init__(
        self,
        rf_features=14,
        nav_features=14,
        hidden_dim=64,
        num_classes=3,
        dropout=0.3
    ):
        super().__init__()

        self.rf_encoder = TemporalEncoder(
            rf_features, hidden_dim, dropout
        )

        self.nav_encoder = TemporalEncoder(
            nav_features, hidden_dim, dropout
        )

        self.nav_mask_projection = nn.Linear(1, hidden_dim)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )

        self.consistency_branch = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU()
        )

        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Sigmoid()
        )

        self.fusion_norm = nn.LayerNorm(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def get_representation(self, x_rf, x_nav, nav_mask):
        rf_seq = self.rf_encoder(x_rf)
        nav_seq = self.nav_encoder(x_nav)

        mask_embedding = self.nav_mask_projection(nav_mask)
        nav_seq = nav_seq + mask_embedding

        cross_seq, _ = self.cross_attention(
            query=rf_seq,
            key=nav_seq,
            value=nav_seq
        )

        consistency_input = torch.cat(
            [
                rf_seq,
                nav_seq,
                torch.abs(rf_seq - nav_seq),
                rf_seq * nav_seq
            ],
            dim=-1
        )

        consistency_seq = self.consistency_branch(consistency_input)

        rf_summary = rf_seq.mean(dim=1)
        nav_summary = nav_seq.mean(dim=1)
        consistency_summary = consistency_seq.mean(dim=1)
        cross_summary = cross_seq.mean(dim=1)

        gate = self.fusion_gate(
            torch.cat(
                [rf_summary, nav_summary, cross_summary],
                dim=-1
            )
        )

        gated_fusion = (
            gate * cross_summary
            + (1.0 - gate) * rf_summary
        )

        return torch.cat(
            [gated_fusion, nav_summary, consistency_summary],
            dim=-1
        )

    def forward(self, x_rf, x_nav, nav_mask):
        representation = self.get_representation(
            x_rf, x_nav, nav_mask
        )
        return self.classifier(representation)
