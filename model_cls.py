import torch
import torch.nn as nn
import torch.nn.functional as F

from features import VECTOR_LEN

EXTRA_DIM = 12 + VECTOR_LEN  # 12 wrist-to-face deltas + 153 frame velocity


def _enrich_features(x):
    # x: (B, T, 153). Pose block [126:153] -> (B, T, 9, 3)
    # POSE_KEEP order: 0=nose, 1=L_ear, 2=R_ear, 3=L_shoulder, 4=R_shoulder,
    # 5=L_elbow, 6=R_elbow, 7=L_wrist, 8=R_wrist
    pose = x[:, :, 126:153].view(x.size(0), x.size(1), 9, 3)
    nose, l_ear, r_ear = pose[:, :, 0], pose[:, :, 1], pose[:, :, 2]
    l_wrist, r_wrist = pose[:, :, 7], pose[:, :, 8]
    rel = torch.cat([
        l_wrist[:, :, :2] - nose[:, :, :2],
        r_wrist[:, :, :2] - nose[:, :, :2],
        l_wrist[:, :, :2] - l_ear[:, :, :2],
        r_wrist[:, :, :2] - r_ear[:, :, :2],
        l_wrist[:, :, :2] - pose[:, :, 3, :2],  # L_wrist - L_shoulder
        r_wrist[:, :, :2] - pose[:, :, 4, :2],  # R_wrist - R_shoulder
    ], dim=-1)  # (B, T, 12)
    vel = torch.zeros_like(x)
    vel[:, 1:] = x[:, 1:] - x[:, :-1]
    return torch.cat([x, rel, vel], dim=-1)


class ISLGRUClassifier(nn.Module):
    """Bidirectional GRU + attention pooling classifier for isolated words."""

    def __init__(self, num_classes=50, hidden_dim=96, num_layers=2, dropout=0.3):
        super().__init__()
        in_dim = VECTOR_LEN + EXTRA_DIM
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            hidden_dim, hidden_dim, num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, lengths):
        lengths = lengths.to(x.device)
        x = self.proj(_enrich_features(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out_packed, batch_first=True, total_length=x.size(1)
        )
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        scores = self.attn(out).squeeze(-1).masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (out * weights).sum(dim=1)
        return self.fc(self.drop(pooled))


if __name__ == "__main__":
    model = ISLGRUClassifier(num_classes=50)
    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(2, 30, 153)
    out = model(x, torch.tensor([30, 17]))
    print(f"params: {params}")
    print(f"input: {tuple(x.shape)} -> output: {tuple(out.shape)}")
    print("model_cls.py ok")