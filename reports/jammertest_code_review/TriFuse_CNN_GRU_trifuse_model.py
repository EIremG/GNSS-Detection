FILE: TriFuse_CNN_GRU\trifuse_model.py
TOTAL LINES: 96

   2: import torch
   3: import torch.nn as nn
   6: class TriFuseCNNGRU(nn.Module):
  10:         input_features=61,
  21:                 in_channels=input_features,
  38:             input_size=input_features,
  40:             batch_first=True,
  58:             batch_first=True
  66:         # x: (batch, time, features)
  70:         cnn_features = self.cnn(cnn_input)
  71:         cnn_features = cnn_features.transpose(1, 2)
  74:         gru_features, _ = self.gru(x)
  77:         cnn_features = self.cnn_projection(cnn_features)
  78:         gru_features = self.gru_projection(gru_features)
  81:         attended_features, _ = self.cross_attention(
  82:             query=cnn_features,
  83:             key=gru_features,
  84:             value=gru_features
  88:             cnn_features + attended_features
