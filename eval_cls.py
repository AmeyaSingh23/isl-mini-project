import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from model_cls import ISLGRUClassifier
from train_cls import LandmarkDataset, collate as collate_fn
from train_cls import load_dataset, stratified_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best_cls.pt")
    ap.add_argument("--data-dir", default="C:/isl-data/include50-landmarks")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    glosses = vocab
    gloss_to_idx = {g: i for i, g in enumerate(glosses)}
    print(f"loaded {args.model}, {len(vocab)} glosses")

    folder_vocab, items = load_dataset(args.data_dir)
    _, val_items = stratified_split(items, folder_vocab)
    val_items = [(p, gloss_to_idx[folder_vocab[i]]) for p, i in val_items]
    print(f"val clips: {len(val_items)}")

    model = ISLGRUClassifier(num_classes=len(vocab)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    loader = DataLoader(LandmarkDataset(val_items), batch_size=16,
                        shuffle=False, collate_fn=collate_fn)
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, lengths, y in loader:
            logits = model(x.to(device), lengths.to(device))
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_true.extend(y.tolist())

    n = len(vocab)
    matrix = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    correct = int(np.trace(matrix))
    print(f"overall val acc: {correct}/{len(y_true)} = {correct / len(y_true):.3f}")

    per_class = []
    for i, g in enumerate(vocab):
        total = int(matrix[i].sum())
        acc = matrix[i, i] / total if total else 0.0
        per_class.append((acc, g, int(matrix[i, i]), total))
    print("per-class accuracy (worst first):")
    for acc, g, c, total in sorted(per_class):
        print(f"  {g}: {c}/{total} = {acc:.2f}")

    confusions = []
    for i in range(n):
        for j in range(n):
            if i != j and matrix[i, j] > 0:
                confusions.append((int(matrix[i, j]), vocab[i], vocab[j]))
    print("top confusions:")
    for count, t, p in sorted(confusions, reverse=True)[:20]:
        print(f"  {t} -> {p}: {count}")

    np.save("confusion_matrix.npy", matrix)
    print("saved confusion_matrix.npy")


if __name__ == "__main__":
    main()