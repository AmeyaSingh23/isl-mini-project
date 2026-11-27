import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_DIM = 153
HIDDEN_DIM = 128
NUM_LAYERS = 2
NUM_CLASSES = 61  # 60 glosses + 1 CTC blank
DROPOUT = 0.2


class ISLGRUCTC(nn.Module):
    """GRU + CTC model: [T, 153] landmarks -> gloss log-probs."""

    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                 num_layers=NUM_LAYERS, num_classes=NUM_CLASSES,
                 dropout=DROPOUT):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: (batch, time, 153)
        out, _ = self.gru(x)
        logits = self.fc(out)  # (batch, time, 61)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.transpose(0, 1)  # (time, batch, 61) for CTCLoss


if __name__ == "__main__":
    model = ISLGRUCTC()
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")
    x = torch.randn(2, 30, INPUT_DIM)
    out = model(x)
    print(f"input: {tuple(x.shape)} -> output: {tuple(out.shape)}")
    print("model.py ok")