"""Train ISLGRUCTC on [T, 153] .npy files.

Data layout (from extract_landmarks.py bulk mode):
    data_dir/
        HELLO/
            clip1.npy
            clip2.npy
        THANKYOU/
            clip1.npy

Each .npy is one isolated sign, label = parent folder name.
Sidecar *_hands_present.npy files are ignored.
Saves best model + vocab to --out (.pt file).
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from features import VECTOR_LEN
from model import ISLGRUCTC


def load_vocab(data_dir):
    """Build gloss -> index from folder names. Index 0 is CTC blank."""
    data_dir = Path(data_dir)
    glosses = set()
    for path in data_dir.rglob("*.npy"):
        if path.name.endswith("_hands_present.npy"):
            continue
        glosses.add(path.parent.name)
    glosses = sorted(glosses)
    vocab = {gloss: i + 1 for i, gloss in enumerate(glosses)}
    return vocab


def collect_files(data_dir, vocab):
    """Return list of (npy path, [label index]) for isolated signs."""
    data_dir = Path(data_dir)
    items = []
    for path in sorted(data_dir.rglob("*.npy")):
        if path.name.endswith("_hands_present.npy"):
            continue
        gloss = path.parent.name
        if gloss not in vocab:
            continue
        items.append((path, [vocab[gloss]]))
    return items


class LandmarkDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        arr = np.load(path).astype(np.float32)
        return arr, label


def collate_fn(batch):
    """Pad variable-length clips in a batch to the longest T."""
    max_len = max(arr.shape[0] for arr, _ in batch)
    batch_size = len(batch)
    padded = np.zeros((batch_size, max_len, VECTOR_LEN), dtype=np.float32)
    targets = []
    input_lengths = []
    target_lengths = []
    for i, (arr, label) in enumerate(batch):
        padded[i, : arr.shape[0]] = arr
        targets.extend(label)
        input_lengths.append(arr.shape[0])
        target_lengths.append(len(label))
    return (
        torch.from_numpy(padded),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
        [label for _, label in batch],
    )


def greedy_decode(log_probs, input_lengths):
    """Argmax per frame, collapse repeats, drop blank (0)."""
    # log_probs: (T, B, C)
    pred = log_probs.argmax(dim=2).cpu().numpy()
    decoded = []
    for b in range(pred.shape[1]):
        seq = []
        prev = None
        for t in range(int(input_lengths[b])):
            cur = int(pred[t, b])
            if cur != prev and cur != 0:
                seq.append(cur)
            prev = cur
        decoded.append(seq)
    return decoded


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for padded, targets, in_lens, tgt_lens, labels in loader:
            padded = padded.to(device)
            targets = targets.to(device)
            in_lens = in_lens.to(device)
            tgt_lens = tgt_lens.to(device)
            log_probs = model(padded)
            loss = criterion(log_probs, targets, in_lens, tgt_lens)
            total_loss += loss.item()
            decoded = greedy_decode(log_probs, in_lens)
            for pred_seq, true_seq in zip(decoded, labels):
                if pred_seq == true_seq:
                    correct += 1
                total += 1
    return total_loss / max(len(loader), 1), correct / max(total, 1)

def main():
    parser = argparse.ArgumentParser(description="Train GRU-CTC on .npy landmarks")
    parser.add_argument("--data-dir", required=True, help="folder with <gloss>/<clip>.npy files")
    parser.add_argument("--out", default="best.pt", help="where to save the best model")
    parser.add_argument("--epochs", type=int, default=30, help="training passes over the data")
    parser.add_argument("--batch-size", type=int, default=16, help="clips per batch")
    parser.add_argument("--val-split", type=float, default=0.2, help="fraction held out for validation")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    vocab = load_vocab(args.data_dir)
    if not vocab:
        raise SystemExit(f"no .npy files found in {args.data_dir}")
    print(f"glosses: {len(vocab)}  {sorted(vocab)}")

    items = collect_files(args.data_dir, vocab)
    # Stratified split: each gloss gets its own val share, so no gloss
    # ends up with 0 samples in val (or train) by bad luck.
    from collections import defaultdict
    by_label = defaultdict(list)
    for item in items:
        by_label[item[1][0]].append(item)
    train_items, val_items = [], []
    for group in by_label.values():
        random.shuffle(group)
        if len(group) > 1:
            n_val_g = max(1, int(len(group) * args.val_split))
            val_items.extend(group[:n_val_g])
            train_items.extend(group[n_val_g:])
        else:
            train_items.extend(group)
    random.shuffle(train_items)
    random.shuffle(val_items)
    print(f"train clips: {len(train_items)}  val clips: {len(val_items)}")

    train_loader = DataLoader(
        LandmarkDataset(train_items), batch_size=args.batch_size,
        shuffle=True, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        LandmarkDataset(val_items), batch_size=args.batch_size,
        shuffle=False, collate_fn=collate_fn,
    )

    num_classes = len(vocab) + 1  # +1 for CTC blank (index 0)
    model = ISLGRUCTC(num_classes=num_classes).to(device)
    print(f"model outputs: {num_classes} (incl. blank)")

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for padded, targets, in_lens, tgt_lens, _ in train_loader:
            padded = padded.to(device)
            targets = targets.to(device)
            in_lens = in_lens.to(device)
            tgt_lens = tgt_lens.to(device)
            optimizer.zero_grad()
            log_probs = model(padded)
            loss = criterion(log_probs, targets, in_lens, tgt_lens)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / max(len(train_loader), 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"epoch {epoch}/{args.epochs}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  val acc {val_acc:.3f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {"state_dict": model.state_dict(), "vocab": vocab, "num_classes": num_classes},
                args.out,
            )
            print(f"  saved best to {args.out} (val acc {best_acc:.3f})")

    out_path = Path(args.out)
    vocab_path = out_path.with_suffix(".vocab.json")
    vocab_path.write_text(json.dumps(vocab, indent=2))
    print(f"done. best val acc {best_acc:.3f}, model {args.out}, vocab {vocab_path}")


if __name__ == "__main__":
    main()