import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model_cls import ISLGRUClassifier


class LandmarkDataset(Dataset):
    def __init__(self, items, gloss_to_idx):
        # items: list of (path, gloss)
        self.items = items
        self.gloss_to_idx = gloss_to_idx

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, gloss = self.items[i]
        arr = np.load(path).astype(np.float32)
        return torch.from_numpy(arr), self.gloss_to_idx[gloss]


def collate_fn(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    x_padded = nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=0.0)
    y = torch.tensor(ys, dtype=torch.long)
    return x_padded, lengths, y


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, lengths, y in loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            logits = model(x, lengths)
            loss = criterion(logits, y)
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return total_loss / total, correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # Build vocab from folder names, skip hands_present sidecars and Extra folders
    files = []
    for path in sorted(Path(args.data_dir).rglob("*.npy")):
        if path.name.endswith("_hands_present.npy"):
            continue
        gloss = path.parent.name
        if gloss.lower() == "extra":
            continue
        files.append((path, gloss))

    glosses = sorted(set(g for _, g in files))
    gloss_to_idx = {g: i for i, g in enumerate(glosses)}
    print(f"glosses: {len(glosses)}  {glosses}")

    # Stratified split per gloss, 80% train / 20% val, seed 42
    by_gloss = defaultdict(list)
    for item in files:
        by_gloss[item[1]].append(item)
    rng = random.Random(42)
    train_items, val_items = [], []
    for gloss, items in by_gloss.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * 0.2)))
        val_items += items[:n_val]
        train_items += items[n_val:]
    print(f"train clips: {len(train_items)}  val clips: {len(val_items)}")

    train_ds = LandmarkDataset(train_items, gloss_to_idx)
    val_ds = LandmarkDataset(val_items, gloss_to_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = ISLGRUClassifier(num_classes=len(glosses)).to(device)
    print(f"model outputs: {len(glosses)}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    best_val_acc = -1.0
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
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total += len(y)
        train_loss /= train_total
        train_acc = train_correct / train_total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"epoch {epoch}/{args.epochs}  train loss {train_loss:.4f}  train acc {train_acc:.3f}  val loss {val_loss:.4f}  val acc {val_acc:.3f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "vocab": glosses, "num_classes": len(glosses)}, args.out)
            Path(args.out + ".vocab.json").write_text(json.dumps(glosses))
            print(f"  saved best to {args.out} (val acc {val_acc:.3f})")

    print(f"done. best val acc {best_val_acc:.3f}, model {args.out}, vocab {args.out}.vocab.json")


if __name__ == "__main__":
    main()