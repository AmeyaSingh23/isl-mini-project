import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model_cls import ISLGRUClassifier
from train_cls import LandmarkDataset, collate as collate_fn
import random
from collections import defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--model", default="best_cls.pt")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    print(f"loaded {args.model}, {len(vocab)} glosses")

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

    by_gloss = defaultdict(list)
    for item in files:
        by_gloss[item[1]].append(item)
    rng = random.Random(42)
    val_items = []
    for gloss, items in by_gloss.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * 0.2)))
        val_items += items[:n_val]
    print(f"val clips: {len(val_items)}")

    val_items = [(path, gloss_to_idx[gloss]) for path, gloss in val_items]
    val_ds = LandmarkDataset(val_items)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)

    model = ISLGRUClassifier(num_classes=len(glosses)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # confusion matrix: rows = true, cols = predicted
    cm = np.zeros((len(glosses), len(glosses)), dtype=int)
    with torch.no_grad():
        for x, lengths, y in val_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            logits = model(x, lengths)
            pred = logits.argmax(1).cpu().numpy()
            true = y.cpu().numpy()
            for t, pr in zip(true, pred):
                cm[t, pr] += 1

    correct = int(np.trace(cm))
    total = int(cm.sum())
    print(f"overall val acc: {correct}/{total} = {correct/total:.3f}")

    print("\nper-class accuracy (worst first):")
    per_class = []
    for i, g in enumerate(glosses):
        n = int(cm[i].sum())
        acc = cm[i, i] / n if n else 0.0
        per_class.append((acc, g, int(cm[i, i]), n))
    per_class.sort()
    for acc, g, c, n in per_class:
        print(f"{acc:.2f}  {g}: {c}/{n}")

    print("\nworst confusions (true -> predicted, count):")
    conf = []
    for i in range(len(glosses)):
        for j in range(len(glosses)):
            if i != j and cm[i, j] > 0:
                conf.append((int(cm[i, j]), glosses[i], glosses[j]))
    conf.sort(reverse=True)
    for c, t, pr in conf[:20]:
        print(f"{c}x  {t} -> {pr}")

    np.save("confusion_matrix.npy", cm)
    print("\nsaved confusion_matrix.npy")


if __name__ == "__main__":
    main()