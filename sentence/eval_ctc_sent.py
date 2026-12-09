"""Evaluate a saved CTC sentence checkpoint: val WER, exact-sentence
accuracy, and sample decodes (reference vs predicted gloss + English).

Usage:
  python eval_ctc_sent.py --model models/best_ctc_sent100.pt \
      --landmarks-dir landmarks --manifest manifest.csv \
      --gloss-map gloss_map.csv --sentences 101
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from train_ctc_sent import ISLGRUCTC, SentDataset, collate, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--landmarks-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gloss-map", required=True)
    ap.add_argument("--sentences", type=int, default=101)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=["val", "train"], default="val")
    args = ap.parse_args()

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    cfg = ckpt.get("config", {})
    idx2gloss = {i: g for g, i in vocab.items()}
    gloss_rows = {r["sentence_id"].strip(): r["gloss_sequence"].split()
                  for r in csv.DictReader(open(args.gloss_map, encoding="utf-8"))}
    english = {r["sentence_id"].strip(): r["english"].strip()
               for r in csv.DictReader(open(args.gloss_map, encoding="utf-8"))}
    all_sids = sorted(gloss_rows, key=lambda s: (len(s), s))
    use_sids = set(all_sids[:args.sentences])

    lm_dir = Path(args.landmarks_dir)
    items_by_sid = defaultdict(list)
    for r in csv.DictReader(open(args.manifest, encoding="utf-8")):
        sid = r["sentence_id"].strip()
        if sid not in use_sids:
            continue
        path = lm_dir / r["clip"].strip()
        if not path.exists():
            continue
        if np.load(path, mmap_mode="r").shape[0] > 300:
            continue
        hands = np.load(path.with_name(path.stem + "_hands_present.npy"))
        if 1 - hands.any(axis=1).mean() > 0.6:
            continue
        items_by_sid[sid].append((path, [vocab[g] for g in gloss_rows[sid]]))

    rng = random.Random(args.seed)
    train_items, val_items = [], []
    for sid, group in sorted(items_by_sid.items()):
        group = group[:]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * 0.2)) if len(group) > 1 else 0
        val_items.extend(group[:n_val])
        train_items.extend(group[n_val:])
    items = val_items if args.split == "val" else train_items
    print(f"{args.split} clips: {len(items)}")

    model = ISLGRUCTC(num_classes=ckpt["num_classes"],
                      enrich=cfg.get("enrich", False),
                      conv_front=cfg.get("conv_front", False),
                      bidirectional=cfg.get("bidirectional", False))
    model.load_state_dict(ckpt["state_dict"])
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    loader = DataLoader(SentDataset(items, train=False, trim=cfg.get("trim", False)),
                        batch_size=16, shuffle=False, collate_fn=collate)
    loss, wer, exact, samples = evaluate(model, loader, criterion, torch.device("cpu"))
    print(f"loss {loss:.4f}  WER {wer:.3f}  exact-sentence {exact:.3f}  "
          f"(checkpoint best_val_wer={ckpt.get('best_val_wer')}, epoch={ckpt.get('best_epoch')})")
    print("sample decodes:")
    # samples are (true, pred) in loader order; recover sentence ids
    flat_sids = []
    for sid, group in sorted(items_by_sid.items()):
        g = group[:]
        random.Random(args.seed)  # not needed; order preserved below
    # simpler: rebuild sid list in the same order items were built
    sid_of = {}
    for (path, label), sid in zip(items, [s for s in sorted(items_by_sid) for _ in items_by_sid[s]]):
        sid_of[id(path)] = sid
    for (true_seq, pred_seq), (path, _label) in zip(samples[:15], items[:15]):
        ref = " ".join(idx2gloss[i] for i in true_seq)
        hyp = " ".join(idx2gloss[i] for i in pred_seq) or "(empty)"
        print(f"  REF: {ref}\n  HYP: {hyp}")


if __name__ == "__main__":
    main()
