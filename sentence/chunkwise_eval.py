"""Chunk-wise (limited-lookahead) evaluation of the bidirectional
101-sentence model: latency-WER trade-off.

Method: the trained BiGRU is run with its backward passes restricted so
the backward state at output step t sees only frames t..t+L (sliding
lookahead window, zero state at the window end). Forward passes stay
causal. L >= T reproduces the offline model exactly (verified below
against the standard forward: WER must match Run C's 0.398).

Latency accounting: the conv front-end has stride 2, kernel 5, padding 2,
so output step t reads input frames [2t-2, 2t+2]. A lookahead of L output
steps therefore means the output at input frame 2t is emitted after input
frame 2t+2+2L has arrived: effective lookahead = 2L+2 input frames
(= (2L+2)/30 s at 30 fps). Compute time is measured per clip on this
sandbox CPU (batch 1) and reported as ms per input frame; these are
sandbox timings, not HP timings.

Endpoints: L=0 is the bidirectional model with no future context beyond
the conv kernel (still not a true streaming model — its backward state
within the window helps); the true streaming endpoint is the
unidirectional Run B checkpoint, re-evaluated here on the same val split.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from train_ctc_sent import ISLGRUCTC, edit_distance, enrich_features, trim_idle
from decode_sent import build_items, greedy

BASE = Path(__file__).parent


def make_cell(grU_weight_ih, weight_hh, bias_ih, bias_hh, input_size, hidden):
    cell = nn.GRUCell(input_size, hidden)
    with torch.no_grad():
        cell.weight_ih.copy_(grU_weight_ih)
        cell.weight_hh.copy_(weight_hh)
        cell.bias_ih.copy_(bias_ih)
        cell.bias_hh.copy_(bias_hh)
    return cell


class ChunkedBiGRU:
    """Reimplements ISLGRUCTC(bidirectional) forward with lookahead-L
    backward passes. Weights are copied from the trained model."""

    def __init__(self, model: ISLGRUCTC):
        self.model = model
        g = model.gru
        H = g.hidden_size
        self.H = H
        self.f0 = make_cell(g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0, g.input_size, H)
        self.b0 = make_cell(g.weight_ih_l0_reverse, g.weight_hh_l0_reverse, g.bias_ih_l0_reverse, g.bias_hh_l0_reverse, g.input_size, H)
        self.f1 = make_cell(g.weight_ih_l1, g.weight_hh_l1, g.bias_ih_l1, g.bias_hh_l1, 2 * H, H)
        self.b1 = make_cell(g.weight_ih_l1_reverse, g.weight_hh_l1_reverse, g.bias_ih_l1_reverse, g.bias_hh_l1_reverse, 2 * H, H)
        self.dropout_p = g.dropout

    def _fwd(self, cell, x):
        T = x.shape[0]
        h = torch.zeros(self.H)
        outs = []
        for t in range(T):
            h = cell(x[t], h)
            outs.append(h)
        return torch.stack(outs)

    def _bwd_window(self, cell, x, L):
        T = x.shape[0]
        outs = [None] * T
        for t in range(T - 1, -1, -1):
            end = min(t + L, T - 1)
            h = torch.zeros(self.H)
            for s in range(end, t - 1, -1):
                h = cell(x[s], h)
            outs[t] = h
        return torch.stack(outs)

    @torch.no_grad()
    def log_probs(self, arr: np.ndarray, L: int):
        m = self.model
        x = torch.from_numpy(arr).unsqueeze(0)  # (1,T,153)
        if m.enrich:
            x = m.proj(enrich_features(x))
        if m.conv_front:
            x = F.gelu(m.conv(x.transpose(1, 2))).transpose(1, 2)
            x = m.conv_norm(x)
        x = x[0]  # (T,128)
        f0 = self._fwd(self.f0, x)
        b0 = self._bwd_window(self.b0, x, L)
        l0 = torch.cat([f0, b0], dim=-1)
        # GRU inter-layer dropout is identity at eval time
        f1 = self._fwd(self.f1, l0)
        b1 = self._bwd_window(self.b1, l0, L)
        out = torch.cat([f1, b1], dim=-1)
        return F.log_softmax(m.fc(out), dim=-1).numpy()


@torch.no_grad()
def standard_logp(model, arr):
    x = torch.from_numpy(arr).unsqueeze(0)
    lengths = torch.tensor([arr.shape[0]])
    lp = model(x, lengths)
    eff = (arr.shape[0] + 1) // 2 if getattr(model, "conv_front", False) else arr.shape[0]
    return lp[:eff, 0].numpy()


def load_arr(item, trim):
    path, label, sid = item
    arr = np.load(path).astype(np.float32)
    if trim:
        arr = trim_idle(arr, path.with_name(path.stem + "_hands_present.npy"))
    return arr, label, sid


def wer_of(decoded, labels):
    edits = sum(edit_distance(h, r) for h, r in zip(decoded, labels))
    ref = sum(len(r) for r in labels)
    exact = sum(int(h == r) for h, r in zip(decoded, labels))
    return edits / max(ref, 1), exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best_ctc_sent100_bigru.pt")
    ap.add_argument("--uni-model", default="models/best_ctc_sent100.pt")
    args = ap.parse_args()

    ckpt = torch.load(BASE / args.model, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    gloss_rows = {r["sentence_id"].strip(): r["gloss_sequence"].split()
                  for r in csv.DictReader(open(BASE / "gloss_map.csv", encoding="utf-8"))}
    _, val_items = build_items(ckpt, gloss_rows, BASE / "landmarks", BASE / "manifest.csv")
    print(f"val clips: {len(val_items)}")

    model = ISLGRUCTC(num_classes=ckpt["num_classes"], enrich=cfg.get("enrich", False),
                      conv_front=cfg.get("conv_front", False), bidirectional=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    chunked = ChunkedBiGRU(model)
    trim = cfg.get("trim", False)
    clips = [load_arr(it, trim) for it in val_items]
    labels = [c[1] for c in clips]

    # sanity: full-lookahead chunked must reproduce the standard forward
    max_diff = 0.0
    for arr, _, _ in clips[:5]:
        a = standard_logp(model, arr)
        b = chunked.log_probs(arr, L=10 ** 9)
        max_diff = max(max_diff, float(np.abs(a - b).max()))
    print(f"sanity: max |chunked(L=inf) - standard| log-prob diff over 5 clips: {max_diff:.2e}")

    total_frames = sum(c[0].shape[0] for c in clips)
    print(f"\n{'lookahead':>22s} {'WER':>6s} {'exact':>8s} {'compute ms/frame':>17s}")
    for L in [0, 2, 5, 10, 20, 10 ** 9]:
        t0 = time.time()
        decoded = [greedy(chunked.log_probs(arr, L)) for arr, _, _ in clips]
        dt = time.time() - t0
        wer, exact = wer_of(decoded, labels)
        if L > 10 ** 8:
            la = "full clip (offline)"
            ms = float("nan")
        else:
            frames = 2 * L + 2
            la = f"L={L} steps = {frames} frames = {frames/30*1000:.0f} ms"
        print(f"{la:>22s} {wer:6.3f} {exact:4d}/{len(clips):<3d} {dt/total_frames*1000:15.2f}")

    # true streaming endpoint: unidirectional checkpoint, standard forward
    uckpt = torch.load(BASE / args.uni_model, map_location="cpu", weights_only=True)
    ucfg = uckpt.get("config", {})
    umodel = ISLGRUCTC(num_classes=uckpt["num_classes"], enrich=ucfg.get("enrich", False),
                       conv_front=ucfg.get("conv_front", False), bidirectional=False)
    umodel.load_state_dict(uckpt["state_dict"])
    umodel.eval()
    t0 = time.time()
    decoded = [greedy(standard_logp(umodel, arr)) for arr, _, _ in clips]
    dt = time.time() - t0
    wer, exact = wer_of(decoded, labels)
    print(f"{'unidirectional (Run B)':>22s} {wer:6.3f} {exact:4d}/{len(clips):<3d} {dt/total_frames*1000:15.2f}")


if __name__ == "__main__":
    main()
