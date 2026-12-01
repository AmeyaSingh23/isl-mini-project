import torch
import torch.nn as nn

from features import VECTOR_LEN


class ISLGRUClassifier(nn.Module):
    """GRU classifier for isolated words: one label per clip."""

    def __init__(self, num_classes=50, hidden_dim=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            VECTOR_LEN, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths):
        # x: (batch, time, 153), lengths: (batch,)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.gru(packed)
        # h: (num_layers, batch, hidden), take last layer
        return self.fc(h[-1])


if __name__ == "__main__":
    m = ISLGRUClassifier(num_classes=50)
    x = torch.randn(2, 30, 153)
    lengths = torch.tensor([30, 25])
    out = m(x, lengths)
    print(f"params: {sum(p.numel() for p in m.parameters()):,}")
    print(f"input: (2, 30, 153) -> output: {tuple(out.shape)}")
    print("model_cls.py ok")