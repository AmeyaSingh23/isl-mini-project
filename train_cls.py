import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model_cls import ISLGRUClassifier

SEED = 42


def load_dataset(data_dir):
    root = Path(data_dir)
    samples = []
    glosses = set()
    for npy_path in sorted(root.rglob("*.npy")):
        if npy_path.name.endswith("_hands_present.npy"):
            continue
        gloss = npy_path.parent.name
        if gloss.lower() == "extra":
            continue
        glosses.add(gloss)
        samples.append((npy_path, gloss))
    vocab = sorted(glosses)
    gloss_to_idx = {g: i for i, g in enumerate(vocab)}
    items = [(p, gloss_to_idx[g]) for p, g in samples]
    return vocab, items


def stratified_split(items, vocab, seed=SEED, val_fraction=0.2):
    rng = random.Random(seed)
    by_class = {i: [] for i in range(len(vocab))}
    for item in items:
        by_class[item[1]].append(item)
    train, val = [], []
    for idx, group in by_class.items():
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_fraction))
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def team_split(items, vocab):
    """Hold out the last clip of each signer per gloss as team-val."""
    gloss_to_idx = {g: i for i, g in enumerate(vocab)}
    groups = {}
    for path, gloss in items:
        if gloss not in gloss_to_idx:
            continue
        signer = Path(path).stem.split("_")[0]
        key = (gloss_to_idx[gloss], signer)
        groups.setdefault(key, []).append((path, gloss_to_idx[gloss]))
    train, val = [], []
    for group in groups.values():
        group = sorted(group, key=lambda x: str(x[0]))
        if len(group) >= 3:
            val.append(group[-1])
            train.extend(group[:-1])
        else:
            train.extend(group)
    return train, val


def _temporal_warp(arr, rng):
    t = arr.shape[0]
    if t < 8:
        return arr
    factor = rng.uniform(0.7, 1.4)
    new_t = max(8, int(round(t * factor)))
    idx = np.linspace(0, t - 1, new_t)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    frac = (idx - lo)[:, None].astype(np.float32)
    return (arr[lo] * (1 - frac) + arr[hi] * frac).astype(np.float32)


def _frame_dropout(arr, rng):
    if arr.shape[0] < 24:
        return arr
    keep = [i for i in range(arr.shape[0]) if rng.random() > 0.05]
    if len(keep) < 20:
        return arr
    return arr[keep]


def _mirror(arr):
    out = arr.copy()
    left = arr[:, 0:63].reshape(-1, 21, 3).copy()
    right = arr[:, 63:126].reshape(-1, 21, 3).copy()
    left[:, :, 0] *= -1
    right[:, :, 0] *= -1
    out[:, 0:63] = right.reshape(-1, 63)
    out[:, 63:126] = left.reshape(-1, 63)
    pose = arr[:, 126:153].reshape(-1, 9, 3).copy()
    pose[:, :, 0] *= -1
    for a, b in [(1, 2), (3, 4), (5, 6), (7, 8)]:
        tmp = pose[:, a, :].copy()
        pose[:, a, :] = pose[:, b, :]
        pose[:, b, :] = tmp
    out[:, 126:153] = pose.reshape(-1, 27)
    return out


def augment(arr, rng):
    arr = arr.astype(np.float32)
    arr = _temporal_warp(arr, rng)
    arr = _frame_dropout(arr, rng)
    if arr.shape[0] > 24:
        s = rng.randint(0, 4)
        e = rng.randint(0, 4)
        arr = arr[s:arr.shape[0] - e] if e > 0 else arr[s:]
    # hand flicker: zero one hand block for a short run of frames
    if arr.shape[0] > 20 and rng.random() < 0.5:
        start = rng.choice((0, 63))
        run = rng.randint(3, 8)
        f0 = rng.randint(0, arr.shape[0] - run)
        arr[f0:f0 + run, start:start + 63] = 0
    # small 2D rotation (camera roll / hand tilt), zero blocks stay zero
    ang = np.radians(rng.uniform(-10, 10))
    ca, sa = np.cos(ang), np.sin(ang)

    def _rot(block):
        b = block.reshape(-1, 3).copy()
        bx = b[:, 0] * ca - b[:, 1] * sa
        by = b[:, 0] * sa + b[:, 1] * ca
        b[:, 0], b[:, 1] = bx, by
        return b.reshape(block.shape)

    arr[:, 0:63] = _rot(arr[:, 0:63])
    arr[:, 63:126] = _rot(arr[:, 63:126])
    arr[:, 126:153] = _rot(arr[:, 126:153])
    out = arr.copy()
    # Hand shape scale: simulate hand-size normalisation error.
    for start in (0, 63):
        block = out[:, start:start + 63]
        present = np.linalg.norm(block, axis=1) > 0
        scale = rng.uniform(0.92, 1.08)
        block[present] = block[present] * scale
        noise = np.random.normal(0, 0.01, block.shape).astype(np.float32)
        block[present] = block[present] + noise[present]
        out[:, start:start + 63] = block
    # Pose: simulate sitting / camera-height shift.
    pose = out[:, 126:153].reshape(-1, 9, 3)
    pose[:, :, 1] *= rng.uniform(0.88, 1.12)
    pose[:, :, 0] *= rng.uniform(0.94, 1.06)
    dy = rng.uniform(-0.08, 0.08)
    dx = rng.uniform(-0.05, 0.05)
    for kp in (0, 1, 2, 5, 6, 7, 8):
        pose[:, kp, 1] += dy
    for kp in (5, 6, 7, 8):
        pose[:, kp, 0] += dx
    pose_noise = np.random.normal(0, 0.008, pose.shape).astype(np.float32)
    pose = pose + pose_noise
    out[:, 126:153] = pose.reshape(-1, 27)
    if rng.random() < 0.5:
        out = _mirror(out)
    return out.astype(np.float32)


class LandmarkDataset(Dataset):
    def __init__(self, items, augment_data=False):
        self.items = items
        self.augment_data = augment_data
        self.rng = random.Random()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        arr = np.load(path).astype(np.float32)
        if self.augment_data:
            arr = augment(arr, self.rng)
        return torch.from_numpy(arr), label


def collate(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.zeros(len(seqs), max_len, seqs[0].shape[1], dtype=torch.float32)
    for i, s in enumerate(seqs):
        padded[i, :s.shape[0]] = s
    return padded, lengths, torch.tensor(labels, dtype=torch.long)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, lengths, y in loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            logits = model(x, lengths)
            loss_sum += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
    model.train()
    return correct / total, loss_sum / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--extra-data-dir", default="")
    ap.add_argument("--out", default="best_cls_aug.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    vocab, items = load_dataset(args.data_dir)
    print(f"glosses: {len(vocab)}")
    train_items, val_items = stratified_split(items, vocab)
    team_val_items = []
    if args.extra_data_dir:
        extra_vocab, extra_items_raw = load_dataset(args.extra_data_dir)
        extra_raw = [(p, extra_vocab[i]) for p, i in extra_items_raw]
        extra_train, team_val_items = team_split(extra_raw, vocab)
        print(f"extra clips: {len(extra_raw)} (train {len(extra_train)}, team val {len(team_val_items)})")
        train_items = train_items + extra_train * 3
    print(f"train clips: {len(train_items)}, val clips: {len(val_items)}")

    train_ds = LandmarkDataset(train_items, augment_data=True)
    val_ds = LandmarkDataset(val_items, augment_data=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate)
    team_loader = None
    if team_val_items:
        team_ds = LandmarkDataset(team_val_items, augment_data=False)
        team_loader = DataLoader(team_ds, batch_size=args.batch_size,
                                 shuffle=False, collate_fn=collate)

    model = ISLGRUClassifier(num_classes=len(vocab)).to(device)
    print(f"model outputs: {len(vocab)}")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for x, lengths, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += len(y)
        val_acc, val_loss = evaluate(model, val_loader, device)
        score = val_acc
        team_text = ""
        if team_loader is not None:
            team_acc, _ = evaluate(model, team_loader, device)
            score = (val_acc + team_acc) / 2
            team_text = f" team_val_acc {team_acc:.3f}"
        print(f"epoch {epoch}: train_loss {train_loss / train_total:.4f} "
              f"train_acc {train_correct / train_total:.3f} "
              f"val_loss {val_loss:.4f} val_acc {val_acc:.3f}{team_text}")
        if score > best_score:
            best_score = score
            torch.save({"vocab": vocab, "state_dict": model.state_dict(),
                        "val_acc": val_acc}, args.out)
    print(f"best score: {best_score:.3f}")
    print(f"saved {args.out}")
    Path(args.out + ".vocab.json").write_text(json.dumps(vocab, indent=2))
    print(f"saved {args.out}.vocab.json")


if __name__ == "__main__":
    main()