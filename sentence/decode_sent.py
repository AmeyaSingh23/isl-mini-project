"""Decoding comparison for CTC sentence checkpoints.

Decoders (all on the same seed-42 val split the checkpoint trained on):
  greedy     argmax per frame, collapse repeats/blanks (baseline)
  beam       CTC prefix beam search, width 10
  beam+lm    beam search + gloss bigram LM (trained on the train-split
             reference sequences, add-0.1 smoothing, LM weight 0.5,
             fixed a priori, not tuned on val)
  closed     closed-set decoding: exact CTC forward probability of each
             candidate reference sequence, argmax. DISCLOSED CONSTRAINT:
             the decoder may only output one of the candidate sentences
             (closed-subset decoding). It is not open-vocabulary
             recognition and must be reported as such.

Usage:
  python decode_sent.py --model models/best_ctc_stream10.pt
  python decode_sent.py --model models/best_ctc_sent100_bigru.pt --closed-only
"""

import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from train_ctc_sent import ISLGRUCTC, SentDataset, edit_distance

NEG = float("-inf")


def logsumexp2(a, b):
    if a == NEG:
        return b
    if b == NEG:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def greedy(logp):
    seq, prev = [], None
    for t in range(logp.shape[0]):
        cur = int(np.argmax(logp[t]))
        if cur != prev and cur != 0:
            seq.append(cur)
        prev = cur
    return seq


def beam_search(logp, beam_width=10, lm=None, lm_weight=0.0):
    """CTC prefix beam search. Beam entries: prefix -> [p_blank, p_nonblank]
    (log space). LM (optional) scores each newly appended symbol."""
    T, C = logp.shape
    beam = {(): [0.0, NEG]}
    for t in range(T):
        new_beam = {}

        def add(prefix, pb, pnb):
            if prefix in new_beam:
                new_beam[prefix][0] = logsumexp2(new_beam[prefix][0], pb)
                new_beam[prefix][1] = logsumexp2(new_beam[prefix][1], pnb)
            else:
                new_beam[prefix] = [pb, pnb]

        for prefix, (pb, pnb) in beam.items():
            p_total = logsumexp2(pb, pnb)
            last = prefix[-1] if prefix else None
            for c in range(C):
                pc = float(logp[t, c])
                if c == 0:  # blank: prefix unchanged
                    add(prefix, p_total + pc, NEG)
                elif c == last:
                    # repeat of last symbol: collapses (from nonblank),
                    # or extends (from blank)
                    add(prefix, NEG, pnb + pc)
                    ext = prefix + (c,)
                    lm_term = lm_weight * lm.logprob(last, c) if lm else 0.0
                    add(ext, NEG, pb + pc + lm_term)
                else:
                    ext = prefix + (c,)
                    lm_term = lm_weight * lm.logprob(last, c) if lm else 0.0
                    add(ext, NEG, p_total + pc + lm_term)
        ranked = sorted(new_beam.items(),
                        key=lambda kv: logsumexp2(kv[1][0], kv[1][1]),
                        reverse=True)[:beam_width]
        beam = dict(ranked)
    best = max(beam.items(), key=lambda kv: logsumexp2(kv[1][0], kv[1][1]))
    return list(best[0])


class BigramLM:
    def __init__(self, sequences, vocab_size, alpha=0.1):
        self.alpha = alpha
        self.vocab_size = vocab_size  # gloss indices 1..vocab_size
        self.counts = defaultdict(Counter)
        self.totals = Counter()
        for seq in sequences:
            prev = 0  # start symbol = blank index used as BOS marker
            for s in seq:
                self.counts[prev][s] += 1
                self.totals[prev] += 1
                prev = s

    def logprob(self, prev, cur):
        prev = prev if prev is not None else 0
        num = self.counts[prev][cur] + self.alpha
        den = self.totals[prev] + self.alpha * self.vocab_size
        return math.log(num / den)


def ctc_forward_logprob(logp, target):
    """Exact log P(target | logp) via the CTC forward algorithm."""
    T = logp.shape[0]
    ext = [0]
    for s in target:
        ext += [s, 0]
    S = len(ext)
    alpha = np.full((T, S), NEG)
    alpha[0, 0] = logp[0, 0]
    if S > 1:
        alpha[0, 1] = logp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            terms = [alpha[t - 1, s]]
            if s - 1 >= 0:
                terms.append(alpha[t - 1, s - 1])
            if s - 2 >= 0 and ext[s] != 0 and ext[s] != ext[s - 2]:
                terms.append(alpha[t - 1, s - 2])
            m = max(terms)
            alpha[t, s] = (m + math.log(sum(math.exp(x - m) for x in terms))
                           + logp[t, ext[s]]) if m != NEG else NEG
    return logsumexp2(alpha[T - 1, S - 1], alpha[T - 1, S - 2]) if S > 1 else alpha[T - 1, 0]


def build_items(ckpt, gloss_rows, lm_dir, manifest, seed=42):
    vocab = ckpt["vocab"]
    use_sids = set(ckpt["sentences_used"])
    items_by_sid = defaultdict(list)
    for r in csv.DictReader(open(manifest, encoding="utf-8")):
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
    rng = random.Random(seed)
    train_items, val_items = [], []
    for sid, group in sorted(items_by_sid.items()):
        group = group[:]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * 0.2)) if len(group) > 1 else 0
        val_items.extend((p, lab, sid) for p, lab in group[:n_val])
        train_items.extend((p, lab, sid) for p, lab in group[n_val:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


@torch.no_grad()
def clip_logp(model, ds_item, trim):
    path, label, sid = ds_item
    arr = np.load(path).astype(np.float32)
    if trim:
        from train_ctc_sent import trim_idle
        arr = trim_idle(arr, path.with_name(path.stem + "_hands_present.npy"))
    x = torch.from_numpy(arr).unsqueeze(0)
    lengths = torch.tensor([arr.shape[0]])
    log_probs = model(x, lengths)  # (T, 1, C)
    eff = (arr.shape[0] + 1) // 2 if getattr(model, "conv_front", False) else arr.shape[0]
    return log_probs[:eff, 0].numpy(), label, sid


def score(decoder_fn, val_logps):
    edits = ref_total = exact = 0
    rows = []
    for logp, label, sid in val_logps:
        hyp = decoder_fn(logp)
        e = edit_distance(hyp, label)
        edits += e
        ref_total += len(label)
        exact += int(hyp == label)
        rows.append((sid, label, hyp, e))
    return edits / max(ref_total, 1), exact, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--landmarks-dir", default="landmarks")
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--gloss-map", default="gloss_map.csv")
    ap.add_argument("--beam-width", type=int, default=10)
    ap.add_argument("--lm-weight", type=float, default=0.5)
    ap.add_argument("--closed-only", action="store_true",
                    help="only greedy + closed-set (for the 101-sentence model)")
    args = ap.parse_args()

    base = Path(__file__).parent
    ckpt = torch.load(base / args.model if not Path(args.model).is_absolute()
                      else args.model, map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    cfg = ckpt.get("config", {})
    idx2gloss = {i: g for g, i in vocab.items()}
    gloss_rows = {r["sentence_id"].strip(): r["gloss_sequence"].split()
                  for r in csv.DictReader(open(base / args.gloss_map, encoding="utf-8"))}
    train_items, val_items = build_items(ckpt, gloss_rows, base / args.landmarks_dir,
                                         base / args.manifest)
    print(f"model: {args.model}  sentences: {len(ckpt['sentences_used'])}  "
          f"train clips: {len(train_items)}  val clips: {len(val_items)}")

    model = ISLGRUCTC(num_classes=ckpt["num_classes"],
                      enrich=cfg.get("enrich", False),
                      conv_front=cfg.get("conv_front", False),
                      bidirectional=cfg.get("bidirectional", False))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    val_logps = [clip_logp(model, it, cfg.get("trim", False)) for it in val_items]
    candidates = {sid: [vocab[g] for g in gloss_rows[sid]]
                  for sid in ckpt["sentences_used"]}

    def closed(logp, length_norm=False):
        best_sid, best_lp = None, NEG
        for sid, seq in candidates.items():
            lp = ctc_forward_logprob(logp, seq)
            if length_norm:
                lp = lp / max(len(seq), 1)
            if lp > best_lp:
                best_sid, best_lp = sid, lp
        return candidates[best_sid]

    decoders = [("greedy", greedy)]
    if not args.closed_only:
        decoders.append(("beam", lambda lp: beam_search(lp, args.beam_width)))
        lm = BigramLM([lab for _, lab, _ in train_items], len(vocab))
        decoders.append(("beam+lm", lambda lp: beam_search(lp, args.beam_width, lm, args.lm_weight)))
    decoders.append(("closed", closed))
    decoders.append(("closed-ln", lambda lp: closed(lp, length_norm=True)))

    results = {}
    for name, fn in decoders:
        wer, exact, rows = score(fn, val_logps)
        results[name] = (wer, exact, rows)
        print(f"{name:8s}  WER {wer:.3f}  exact {exact}/{len(val_logps)}")

    print("\nper-clip decodes (greedy | closed | closed-ln):")
    for (sid, label, hyp_g, _), (_, _, hyp_c, _), (_, _, hyp_ln, _) in zip(
            results["greedy"][2], results["closed"][2], results["closed-ln"][2]):
        ref = " ".join(idx2gloss[i] for i in label)
        hg = " ".join(idx2gloss[i] for i in hyp_g) or "(empty)"
        hc = " ".join(idx2gloss[i] for i in hyp_c) or "(empty)"
        hln = " ".join(idx2gloss[i] for i in hyp_ln) or "(empty)"
        print(f"  {sid} REF: {ref}\n       greedy: {hg}\n       closed: {hc}\n       closed-ln: {hln}")


if __name__ == "__main__":
    main()
