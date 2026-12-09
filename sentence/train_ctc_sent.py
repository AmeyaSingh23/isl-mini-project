"""Train GRU-CTC on ISL-CSLTR sentence landmarks.

Model: unidirectional GRU (2 layers, 128 hidden, dropout 0.2) + linear,
log-softmax over gloss vocab + CTC blank (index 0). Same architecture
family as the project's model.py, with pack_padded_sequence so padded
frames do not leak into the GRU state.

Data:
  --manifest  CSV with columns: clip (path to .npy, relative to
              --landmarks-dir), sentence_id
  --gloss-map CSV from make_gloss_map.py: sentence_id, gloss_sequence
Split: stratified by sentence_id, seed 42 (each sentence's clips split
80/20 train/val). Metrics: gloss WER (Levenshtein / reference length)
and exact-sentence accuracy, greedy decode.

Augmentation (train only, word-stage ideas): temporal warp 0.7-1.4,
endpoint jitter 0-4 frames, hand-dropout runs (zero one hand block for
3-8 consecutive frames, p=0.5), mirror flip p=0.5, gaussian noise 0.005.

Usage:
  python train_ctc_sent.py --landmarks-dir landmarks --manifest manifest.csv \
      --gloss-map gloss_map.csv --sentences 100 --epochs 150 \
      --out models/best_ctc_sent100.pt
"""

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

INPUT_DIM = 153
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.2


def enrich_features(x):
    """(B,T,153) -> (B,T,318): + 12 wrist-to-face/shoulder deltas (xy)
    + 153 frame-velocity features. Same derived features that fixed the
    word-stage model; computed inside the model, .npy files unchanged.
    Pose kept order: nose0 earL1 earR2 shL3 shR4 elL5 elR6 wrL7 wrR8."""
    pose = x[:, :, 126:153].view(x.shape[0], x.shape[1], 9, 3)
    nose = pose[:, :, 0, :2]
    ear_l, ear_r = pose[:, :, 1, :2], pose[:, :, 2, :2]
    sh_l, sh_r = pose[:, :, 3, :2], pose[:, :, 4, :2]
    wr_l, wr_r = pose[:, :, 7, :2], pose[:, :, 8, :2]
    rel = torch.cat([wr_l - nose, wr_r - nose, wr_l - ear_l, wr_r - ear_r,
                     wr_l - sh_l, wr_r - sh_r], dim=-1)  # 12
    vel = torch.zeros_like(x)
    vel[:, 1:] = x[:, 1:] - x[:, :-1]
    return torch.cat([x, rel, vel], dim=-1)


class ISLGRUCTC(nn.Module):
    def __init__(self, num_classes, input_dim=INPUT_DIM,
                 hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
                 dropout=DROPOUT, enrich=False, conv_front=False,
                 bidirectional=False):
        super().__init__()
        self.enrich = enrich
        self.conv_front = conv_front
        gru_in = input_dim
        if enrich:
            self.proj = nn.Sequential(nn.Linear(318, 128), nn.LayerNorm(128),
                                      nn.Dropout(0.2))
            gru_in = 128
        if conv_front:
            # stride-2 temporal conv: halves T before the GRU, which makes
            # CTC alignment far easier on ~100-frame clips
            self.conv = nn.Conv1d(gru_in, gru_in, kernel_size=5, stride=2, padding=2)
            self.conv_norm = nn.LayerNorm(gru_in)
        self.gru = nn.GRU(gru_in, hidden_dim, num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0,
                          bidirectional=bidirectional)
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), num_classes)

    def forward(self, x, lengths):
        if self.enrich:
            x = self.proj(enrich_features(x))
        if self.conv_front:
            x = F.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)
            x = self.conv_norm(x)
            lengths = (lengths + 1) // 2
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        log_probs = F.log_softmax(self.fc(out), dim=-1)
        return log_probs.transpose(0, 1)  # (T, B, C) for CTCLoss


# ---------------- augmentation ----------------

def temporal_warp(x, rng):
    t = x.shape[0]
    if t < 8:
        return x
    factor = rng.uniform(0.7, 1.4)
    new_t = max(4, int(round(t * factor)))
    idx = np.linspace(0, t - 1, new_t).round().astype(int)
    return x[idx]


def endpoint_jitter(x, rng):
    t = x.shape[0]
    if t <= 16:
        return x
    a = int(rng.integers(0, 5))
    b = int(rng.integers(0, 5))
    if t - a - b < 8:
        return x
    return x[a:t - b if b else t]


def hand_dropout_run(x, rng):
    t = x.shape[0]
    if t <= 12 or rng.random() >= 0.5:
        return x
    x = x.copy()
    block = 0 if rng.random() < 0.5 else 63
    run = int(rng.integers(3, 9))
    start = int(rng.integers(0, max(1, t - run)))
    x[start:start + run, block:block + 63] = 0.0
    return x


def mirror_flip(x):
    """Swap hand blocks, negate x coords, swap pose L/R pairs.
    Pose kept order: nose0, earL1, earR2, shL3, shR4, elL5, elR6, wrL7, wrR8."""
    x = x.copy()
    left = x[:, 0:63].copy()
    x[:, 0:63] = x[:, 63:126]
    x[:, 63:126] = left
    x[:, 0:126:3] *= -1
    pose = x[:, 126:153].reshape(-1, 9, 3)
    pose[:, :, 0] *= -1
    for a, b in [(1, 2), (3, 4), (5, 6), (7, 8)]:
        tmp = pose[:, a].copy()
        pose[:, a] = pose[:, b]
        pose[:, b] = tmp
    x[:, 126:153] = pose.reshape(-1, 27)
    return x


def augment(x, rng):
    x = temporal_warp(x, rng)
    x = endpoint_jitter(x, rng)
    x = hand_dropout_run(x, rng)
    if rng.random() < 0.5:
        x = mirror_flip(x)
    x = x + rng.normal(0, 0.005, x.shape).astype(np.float32)
    return x.astype(np.float32)


# ---------------- data ----------------

def trim_idle(arr, hands_path, margin=3):
    """Trim leading/trailing frames with no hands (keeps `margin` frames)."""
    try:
        h = np.load(hands_path)
    except Exception:
        return arr
    idx = np.where(h.any(axis=1))[0]
    if len(idx) == 0:
        return arr
    a = max(0, int(idx[0]) - margin)
    b = min(len(arr), int(idx[-1]) + margin + 1)
    return arr[a:b] if b - a >= 8 else arr


class SentDataset(Dataset):
    def __init__(self, items, train=False, seed=42, trim=False):
        self.items = items  # (path, [gloss idx])
        self.train = train
        self.seed = seed
        self.trim = trim
        self.epoch = 0
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def _load(self, path):
        if path not in self._cache:
            arr = np.load(path).astype(np.float32)
            if self.trim:
                arr = trim_idle(arr, path.with_name(path.stem + "_hands_present.npy"))
            self._cache[path] = arr
        return self._cache[path]

    def __getitem__(self, idx):
        path, label = self.items[idx]
        arr = self._load(path)
        if self.train:
            rng = np.random.default_rng(self.seed * 100003 + self.epoch * 1009 + idx)
            arr = augment(arr, rng)
        return arr, label


def collate(batch):
    max_len = max(a.shape[0] for a, _ in batch)
    padded = np.zeros((len(batch), max_len, INPUT_DIM), dtype=np.float32)
    targets, in_lens, tgt_lens, labels = [], [], [], []
    for i, (arr, label) in enumerate(batch):
        padded[i, :arr.shape[0]] = arr
        targets.extend(label)
        in_lens.append(arr.shape[0])
        tgt_lens.append(len(label))
        labels.append(label)
    return (torch.from_numpy(padded), torch.tensor(targets, dtype=torch.long),
            torch.tensor(in_lens, dtype=torch.long),
            torch.tensor(tgt_lens, dtype=torch.long), labels)


def greedy_decode(log_probs, in_lens):
    pred = log_probs.argmax(dim=2).cpu().numpy()
    out = []
    for b in range(pred.shape[1]):
        seq, prev = [], None
        for t in range(min(int(in_lens[b]), pred.shape[0])):
            cur = int(pred[t, b])
            if cur != prev and cur != 0:
                seq.append(cur)
            prev = cur
        out.append(seq)
    return out


def edit_distance(a, b):
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, lb + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return dp[lb]


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_edits, total_ref, exact, total = 0.0, 0, 0, 0, 0
    samples = []
    for padded, targets, in_lens, tgt_lens, labels in loader:
        padded, targets = padded.to(device), targets.to(device)
        in_lens, tgt_lens = in_lens.to(device), tgt_lens.to(device)
        log_probs = model(padded, in_lens)
        eff_lens = (in_lens + 1) // 2 if getattr(model, "conv_front", False) else in_lens
        total_loss += criterion(log_probs, targets, eff_lens, tgt_lens).item()
        decoded = greedy_decode(log_probs, eff_lens)
        for pred_seq, true_seq in zip(decoded, labels):
            total_edits += edit_distance(pred_seq, true_seq)
            total_ref += len(true_seq)
            exact += int(pred_seq == true_seq)
            total += 1
            samples.append((true_seq, pred_seq))
    wer = total_edits / max(total_ref, 1)
    return total_loss / max(len(loader), 1), wer, exact / max(total, 1), samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gloss-map", required=True)
    ap.add_argument("--sentences", type=int, default=100,
                    help="use first N sentence_ids (sorted)")
    ap.add_argument("--sentence-ids", default="",
                    help="comma-separated explicit sentence_ids; overrides --sentences "
                         "(added 2026-12-03 for the best-10 subset run)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-augment", action="store_true",
                    help="disable training augmentation (diagnostic)")
    ap.add_argument("--augment-after", type=int, default=0,
                    help="start augmentation only after this epoch "
                         "(CTC alignments form first on clean data)")
    ap.add_argument("--enrich", action="store_true",
                    help="add wrist-to-face + velocity features in-model")
    ap.add_argument("--conv-front", action="store_true",
                    help="stride-2 conv front-end before GRU (needs --enrich)")
    ap.add_argument("--trim", action="store_true",
                    help="trim idle no-hand frames at clip start/end")
    ap.add_argument("--bidirectional", action="store_true",
                    help="bidirectional GRU (offline comparison; not streaming)")
    ap.add_argument("--init-from", default="",
                    help="initialise weights from this checkpoint (resume)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    print(f"device: {device}", flush=True)

    gloss_rows = {r["sentence_id"].strip(): r["gloss_sequence"].split()
                  for r in csv.DictReader(open(args.gloss_map, encoding="utf-8"))}
    all_sids = sorted(gloss_rows, key=lambda s: (len(s), s))
    if args.sentence_ids:
        use_sids = {s.strip() for s in args.sentence_ids.split(",") if s.strip()}
        unknown = use_sids - set(all_sids)
        if unknown:
            raise SystemExit(f"unknown sentence_ids: {sorted(unknown)}")
    else:
        use_sids = set(all_sids[:args.sentences])
    print(f"sentences used: {len(use_sids)} of {len(all_sids)}")

    vocab_words = sorted({g for sid in use_sids for g in gloss_rows[sid]})
    vocab = {g: i + 1 for i, g in enumerate(vocab_words)}
    idx2gloss = {i: g for g, i in vocab.items()}
    print(f"gloss vocab: {len(vocab)} (+blank = {len(vocab)+1} outputs)")

    lm_dir = Path(args.landmarks_dir)
    items_by_sid = defaultdict(list)
    missing = excluded_long = excluded_nohand = 0
    for r in csv.DictReader(open(args.manifest, encoding="utf-8")):
        sid = r["sentence_id"].strip()
        if sid not in use_sids:
            continue
        path = lm_dir / r["clip"].strip()
        if not path.exists():
            missing += 1
            continue
        # Quality filters (documented in RESULTS.md):
        #  - T > 300 frames: continuous multi-take recordings whose label
        #    covers one sentence instance (1 clip in ISL-CSLTR, 4500 frames)
        #  - >60% frames with neither hand detected: detection failures
        arr_len = np.load(path, mmap_mode="r").shape[0]
        if arr_len > 300:
            excluded_long += 1
            continue
        hands = np.load(path.with_name(path.stem + "_hands_present.npy"))
        if 1 - hands.any(axis=1).mean() > 0.6:
            excluded_nohand += 1
            continue
        label = [vocab[g] for g in gloss_rows[sid]]
        items_by_sid[sid].append((path, label))
    print(f"clips with landmarks: {sum(len(v) for v in items_by_sid.values())}, "
          f"missing: {missing}, excluded long: {excluded_long}, "
          f"excluded no-hand: {excluded_nohand}")

    rng = random.Random(args.seed)
    train_items, val_items = [], []
    for sid, group in sorted(items_by_sid.items()):
        group = group[:]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * 0.2)) if len(group) > 1 else 0
        val_items.extend(group[:n_val])
        train_items.extend(group[n_val:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    print(f"train clips: {len(train_items)}  val clips: {len(val_items)}")

    train_ds = SentDataset(train_items, train=not args.no_augment, seed=args.seed,
                           trim=args.trim)
    print(f"augmentation: {'off' if args.no_augment else 'on'}  enrich: {args.enrich}  "
          f"conv_front: {args.conv_front}  trim: {args.trim}")
    val_ds = SentDataset(val_items, train=False, trim=args.trim)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate)

    model = ISLGRUCTC(num_classes=len(vocab) + 1, enrich=args.enrich,
                      conv_front=args.conv_front,
                      bidirectional=args.bidirectional).to(device)
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        model.load_state_dict(init_ckpt["state_dict"])
        print(f"initialised from {args.init_from} "
              f"(best_val_wer={init_ckpt.get('best_val_wer')}, epoch={init_ckpt.get('best_epoch')})")
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)

    best_wer, best_epoch = float("inf"), -1
    if args.init_from:
        best_wer = float(init_ckpt.get("best_val_wer", float("inf")))
        best_epoch = int(init_ckpt.get("best_epoch", -1))
        print(f"resuming: best WER so far {best_wer:.3f} at epoch {best_epoch}")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_ds.epoch = epoch
        train_ds.train = (not args.no_augment) and epoch > args.augment_after
        model.train()
        total_loss = 0.0
        for padded, targets, in_lens, tgt_lens, _ in train_loader:
            padded, targets = padded.to(device), targets.to(device)
            in_lens, tgt_lens = in_lens.to(device), tgt_lens.to(device)
            optimizer.zero_grad()
            log_probs = model(padded, in_lens)
            eff_lens = (in_lens + 1) // 2 if args.conv_front else in_lens
            loss = criterion(log_probs, targets, eff_lens, tgt_lens)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        val_loss, val_wer, val_exact, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        print(f"epoch {epoch}/{args.epochs}  train loss {total_loss/max(len(train_loader),1):.4f}  "
              f"val loss {val_loss:.4f}  val WER {val_wer:.3f}  exact {val_exact:.3f}  "
              f"elapsed {time.time()-t0:.0f}s", flush=True)
        if val_wer < best_wer:
            best_wer, best_epoch = val_wer, epoch
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "vocab": vocab,
                        "num_classes": len(vocab) + 1,
                        "config": {"input_dim": INPUT_DIM, "hidden_dim": HIDDEN_DIM,
                                   "num_layers": NUM_LAYERS, "dropout": DROPOUT,
                                   "enrich": args.enrich, "augment": not args.no_augment,
                                   "conv_front": args.conv_front, "trim": args.trim,
                                   "bidirectional": args.bidirectional},
                        "best_val_wer": best_wer, "best_epoch": best_epoch,
                        "sentences_used": sorted(use_sids)}, args.out)
            print(f"  saved best (WER {best_wer:.3f}) -> {args.out}", flush=True)

    vocab_path = Path(args.out).with_suffix(".vocab.json")
    vocab_path.write_text(json.dumps(vocab, indent=2))
    print(f"done. best val WER {best_wer:.3f} at epoch {best_epoch}")

    # final sample decodes from best checkpoint
    ckpt = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    _, wer, exact, samples = evaluate(model, val_loader, criterion, device)
    print(f"FINAL best-checkpoint val WER {wer:.3f}  exact-sentence {exact:.3f}")
    train_eval_loader = DataLoader(SentDataset(train_items, train=False, trim=args.trim),
                                   batch_size=args.batch_size, shuffle=False,
                                   collate_fn=collate)
    _, twer, texact, _ = evaluate(model, train_eval_loader, criterion, device)
    print(f"FINAL best-checkpoint train WER {twer:.3f}  exact-sentence {texact:.3f} "
          f"(diagnostic: train>>val gap = generalisation problem)")
    print("sample decodes (reference -> predicted):")
    for true_seq, pred_seq in samples[:10]:
        ref = " ".join(idx2gloss[i] for i in true_seq)
        hyp = " ".join(idx2gloss[i] for i in pred_seq) or "(empty)"
        print(f"  REF: {ref}\n  HYP: {hyp}")


if __name__ == "__main__":
    main()
