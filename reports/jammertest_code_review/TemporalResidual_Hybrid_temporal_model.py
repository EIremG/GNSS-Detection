FILE: TemporalResidual_Hybrid\temporal_model.py
TOTAL LINES: 181

   2: import torch
   3: import torch.nn as nn
   6: class TemporalResidualHybrid(nn.Module):
  14:     Model 32 boyutlu Ã¶zellik temsili Ã¼retir.
  20:         input_features,
  35:                 in_channels=input_features,
  41:             nn.BatchNorm1d(cnn_channels),
  51:             nn.BatchNorm1d(cnn_channels),
  65:             batch_first=True,
  78:             batch_first=True
  86:         # 4. FEATURE REPRESENTATION
  89:         self.feature_projection = nn.Sequential(
 104:             (batch_size, sequence_length, input_features)
 107:             (batch_size, representation_dim)
 113:         # (batch, cnn_channels, sequence_length)
 119:         # (batch, sequence_length, gru_hidden * 2)
 138:         features = self.feature_projection(x)
 140:         return features
 144: # MODEL TESTÄ°
 147: if __name__ == "__main__":
 149:     INPUT_FEATURES = 130
 151:     model = TemporalResidualHybrid(
 152:         input_features=INPUT_FEATURES
 158:         INPUT_FEATURES
 163:         output = model(dummy_input)
 165:     print("Model baÅŸarÄ±yla oluÅŸturuldu.")
 171:         for parameter in model.parameters()
 181:     print("Model boyut testi baÅŸarÄ±lÄ±.")
