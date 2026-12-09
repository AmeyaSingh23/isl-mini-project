# ISL sentence (CTC) pipeline — sandbox results

Built overnight 2026-12-02/03 in the Muse sandbox. All numbers below are
from actual run output in this folder (log files named per run). Nothing
here is an HP result — reproduce on the HP with HP_RUNBOOK.md.

## Dataset (ISL-CSLTR, Mendeley DOI 10.17632/kcmpdxky7p.1)

- Downloaded `ISL_CSLRT_Corpus.zip`: 8,905,822,924 bytes, zip integrity
  check passed ("No errors detected").
- Contents: 21,074 files — 687 mp4 videos, 19,899 frame JPGs, 483 .db,
  3 xlsx, 1 gloss CSV, 1 txt.
- **Critical finding:** only 492 of the 687 videos are full sentence
  takes (1920x1080). The other 195 are 240x320 truncated partials
  (verified: a 25-frame partial's wrist trajectory matches the first 25
  frames of its full take at r=0.99). The corpus's own
  `ISL_CSLRT_Corpus details.xlsx` lists exactly the 492 full takes, so
  `manifest.csv` is built from the xlsx only. Training on the partials
  poisons CTC (3-gloss labels on 1-second clips) — first training runs
  plateaued at val WER 0.79-0.88 for this reason.
- Sentences: 101 (the gloss CSV has 101 rows, one more than the
  advertised 100). Clips per sentence: 5 for 82 sentences, 4-7 for the
  rest, 1 for three sentences.
- Glosses: the corpus ships its own gloss annotation
  (`ISL Corpus sign glosses.csv`); `gloss_map.csv` uses it (cleaned:
  punctuation, one typo, DONOT/DONT token normalisation — all flagged).
  Gloss vocabulary: **168 glosses** (+ CTC blank = 169 outputs).
  My rule-based conversion is kept as a cross-check column; 64/101
  sentences flagged `needs_review` (mostly negation/time placement
  where the dataset annotation differs from my rules — dataset wins).
  See GLOSS_NOTES.md. **The gloss map is a draft for Ameya's sign-off.**

## Landmarks

- Extracted for all 687 videos (492 used for training) with the
  project's 153-float pipeline (MediaPipe HolisticLandmarker Tasks API,
  same normalisation as features.py; reimplemented in isl_features.py
  and verified by test_features_equiv.py, all tests pass).
- Verification: 687 clips + 687 sidecars, every clip [T,153] float32
  finite, sidecar lengths match. Frames per clip: min 25, median 95,
  max 4500 (one continuous 180 s recording, a partial — excluded by
  the manifest), total 69,030 frames.
- Both-hands-missing rate: mean 23.7% of frames; 14 clips above 60%
  (detection failures) — excluded from training by the >60% filter.

## Training setup (train_ctc_sent.py)

- Model: GRU-CTC. Unidirectional (streaming) and bidirectional
  (offline comparison) variants; 2 layers, 128 hidden, dropout 0.2.
- Features in-model (`--enrich`): 153 + 12 wrist-to-face/shoulder
  deltas + 153 velocity = 318, projected 318->128 (the word-stage fix).
- `--conv-front`: stride-2 temporal conv halves T before the GRU.
- `--trim`: cut idle no-hand frames at clip ends.
- `--augment-after N`: clean training first (CTC alignments form),
  then augmentation (temporal warp 0.7-1.4, endpoint jitter,
  hand-dropout runs, mirror flip, noise). This ordering mattered:
  with augmentation from epoch 0, train loss plateaued at ~2.3 and
  val WER never moved; clean-first dropped train loss to 0.63 and
  val WER followed.
- Split: stratified by sentence, seed 42, 80/20. Metric: gloss WER
  (Levenshtein/reference length) + exact-sentence accuracy, greedy
  decode. Best checkpoint saved by val WER.

## Results

### Run A — 10-sentence checkpoint (Review-2 scope), unidirectional

- 48 clips (38 train / 10 val), 22-gloss vocab, 324,503 params.
- **Best val WER 0.600 at epoch 208, exact-sentence 0.100**
  (train WER 0.487 at that checkpoint). Log: train_sent10_v3.log.
- Sample decodes (best checkpoint):
  - REF: YOU REPEAT PLEASE -> HYP: YOU REPEAT PLEASE (exact)
  - REF: YOU HIDE SOMETHING -> HYP: YOU HIDE
  - REF: YOU PLEASE TALK SLOWER -> HYP: YOU PLEASE
  - REF: I HELP YOU -> HYP: I YOU
  - REF: DO NOT ABUSE HIM -> HYP: DO NOT PLEASE
  - REF: CONGRATULATIONS -> HYP: YOU NOT PLEASE
  - REF: YOU FREE TODAY -> HYP: YOU HELP YOU
  - REF: DO ME FAVOUR -> HYP: DO HELP HAIR
  - REF: COMB YOU HAIR -> HYP: YOU HIDE
  - REF: BRING WATER ME -> HYP: YOU

### Run B — 101 sentences, unidirectional (streaming model)

- 479 clips (381 train / 98 val), 168-gloss vocab, 343,337 params.
- **Best val WER 0.832 (epoch 10 checkpoint; decodes collapse to
  "I YOU")**. Training stopped at epoch ~181 with val WER flat
  0.85-0.89 while train loss fell — a generalisation wall, not an
  optimisation failure. Log: train_sent100.log.

### Run C — 101 sentences, bidirectional (offline comparison)

- Same data/split as Run B, 661,417 params.
- **Best val WER 0.398, exact-sentence 0.378 (37 of 98 val clips
  decoded perfectly)**, checkpoint at epoch 194. Val loss at that
  checkpoint: 2.84.
- The run was interrupted twice by sandbox restarts (epochs 229 and
  resume epoch 73); a 200-epoch resume from the best checkpoint did
  not beat 0.398 (val WER 0.41-0.49), so the epoch-194 checkpoint is
  final. Logs: train_sent100_bigru.log,
  train_sent100_bigru_resume.log.
- Sample decodes (best checkpoint; English = dataset sentence):
  - REF: YOU HIDE SOMETHING -> HYP: YOU HIDE SOMETHING (exact)
    ("are you hiding something")
  - REF: COMB YOU HAIR -> HYP: COMB YOU HAIR (exact)
  - REF: CONGRATULATIONS -> HYP: CONGRATULATIONS (exact)
  - REF: DO NOT BE STUBBORN -> HYP: DO NOT BE STUBBORN (exact)
  - REF: DO NOT HURT ME -> HYP: DO NOT HURT ME (exact)
  - REF: DO NOT MAKE ME ANGRY -> HYP: DO NOT MAKE ME ANGRY (exact)
  - REF: DO NOT TAKE IT HEART -> HYP: DO NOT TAKE IT HEART (exact)
  - REF: BRING WATER ME -> HYP: YOU WATER ME
  - REF: DO ME FAVOUR -> HYP: ME FAVOUR
  - REF: I HELP YOU -> HYP: WE I HELP WITH YOU
  - REF: YOU FREE TODAY -> HYP: I DO NOT AGREE
  - REF: YOU REPEAT PLEASE -> HYP: THAT KIND YOU
  - REF: YOU PLEASE TALK SLOWER -> HYP: COMB PREPARE BED
  - REF: DO NOT ABUSE HIM -> HYP: INTO HIM
  - REF: DO NOT WORRY -> HYP: WE TRAIN LEAVE

### What the three runs together say

- The pipeline learns: with clean labels, enriched features, and
  clean-first training, CTC alignments form and val decodes become
  real gloss sequences (Run C: 37/98 exact).
- Directionality is the current wall for the streaming model:
  unidirectional WER 0.83 (collapsed) vs bidirectional 0.40 on
  identical data. Bidirectional sees future frames, which makes
  alignment far easier; the live demo cannot. Closing this gap is a
  data problem first (team sentence recordings, as with the word
  stage), then a modelling problem (e.g. initialise/distil the
  unidirectional model from the bidirectional one).

## Honest limitations

1. **Data size.** 381 training clips for 168 glosses is far below what
   continuous sign recognition normally needs (published systems use
   10k-100k+ clips). Many glosses occur in only one sentence (4 train
   clips). WER ~0.4 (BiGRU) is a feasibility signal, not a usable
   translator yet.
2. **Signer gap.** Val clips are unseen takes from ISL-CSLTR's 7
   signers; the team has not recorded sentences yet. The word stage
   showed the same gap (val 100% vs live 5/15) and fixed it with team
   recordings. Expect the same remedy here: record the team signing
   10-20 sentences, add as extra training data.
3. **Unidirectional vs bidirectional.** The streaming story needs the
   unidirectional model, which currently does not generalise at 101
   sentences (WER 0.83). Bidirectional (0.40) shows the pipeline and
   features carry the signal; closing the unidirectional gap needs
   more data (team sentences) and possibly a unidirectional model
   distilled/initialised from the bidirectional one.
4. **Gloss map is a draft.** Dataset glosses were used, but 64/101
   sentences carry review flags (function words in glosses, XXXXXXXX
   placeholders, one near-duplicate sentence pair S047/S050).
5. **Val split caveat.** Stratified by sentence, not by signer (the
   corpus does not label signers per video), so val WER is optimistic
   vs a truly unseen signer — same caveat as the word stage's random
   split. Team sentence recordings are the real signer test.
6. Sandbox CPU only (4 cores); HP numbers will differ slightly.

## Update 2026-12-03 (evening) — no-recording improvements

Team sentence recordings were declined (exams; no time to record), so
three improvements that need no new data were run instead. Results are
organised as two decoding modes of the same landmark pipeline:

- **Live mode** — causal decoding for conversation: the unidirectional
  (streaming) model, and the bidirectional model restricted to a
  limited lookahead (chunk-wise). Latency is the constraint.
- **Video mode** — the full clip is available (recorded video,
  review-after-the-fact): the bidirectional model with no lookahead
  limit. Accuracy is the constraint.

All numbers below are from actual runs on 2026-12-03 (logs:
train_stream10.log; scripts: select_subset.py, decode_sent.py,
chunkwise_eval.py). Same split (stratified by sentence, seed 42, 80/20),
same features and training recipe as Runs A–C unless stated.

### Run D setup — best-10 subset selection

Criteria (select_subset.py): eligibility = >= 5 usable clips and gloss
length 2–4; then greedy maximisation of
`usable_clips + 0.75 * new_glosses_covered - 2.0 * mean_Jaccard_overlap
- 0.25 * needs_review_flag`. 61 of 101 sentences were eligible.

| ID | English | Gloss sequence | Clips (train/val) | Gloss review flag |
|---|---|---|---|---|
| S051 | i enjoyed a lot | I ENJOYED A LOT | 6 (5/1) | yes |
| S068 | serve the food | SERVE FOOD | 7 (6/1) | no |
| S022 | he she is my friend | HE SHE MY FRIEND | 5 (4/1) | no |
| S061 | let him take time | LET HIM TAKE TIME | 5 (4/1) | no |
| S073 | thank you so much | THANK YOU SO MUCH | 5 (4/1) | no |
| S012 | do not hurt me | DO NOT HURT ME | 5 (4/1) | yes |
| S087 | what is your phone number | WHAT YOUR PHONE NUMBER | 5 (4/1) | yes |
| S070 | speak softly | SPEAK SOFTLY | 6 (5/1) | no |
| S017 | go and sleep | GO SLEEP | 6 (5/1) | yes |
| S075 | This place is beautiful | THIS PLACE BEAUTIFUL | 5 (4/1) | no |

Subset totals: 45 train / 10 val clips, 33-gloss vocabulary. The greedy
distinctiveness term produced **fully disjoint gloss sets** — every one
of the 33 glosses occurs in exactly one sentence (mean Jaccard 0.0 at
every pick). Consequence, measured below: distinctiveness helps
closed-set decoding tell sentences apart, but each gloss is trained on
only one sentence's ~4–6 clips, which starves the acoustic model
compared with Run A's shared-vocabulary subset (22 glosses, e.g. YOU in
many sentences).

### Live mode — streaming and chunk-wise results

**Run D: unidirectional GRU-CTC on the best-10 subset**
(models/best_ctc_stream10.pt; 600 epochs, lr 0.002, enrich + conv-front
+ trim, augment-after 200 — Run A's recipe). Best checkpoint epoch 206.
Val = 10 clips (1 per sentence).

| Decoder | Val WER | Exact |
|---|---|---|
| Greedy | 0.788 | 1/10 |
| Beam (width 10) | 0.788 | 1/10 |
| Beam + gloss bigram LM | 0.758 | 3/10 |
| Closed-set (10 candidates) | 0.758 | 3/10 |
| Closed-set, length-normalised | 0.667 | 4/10 |

Honest reading: **Run D greedy (0.788) is worse than Run A's first-10
subset (0.600)**, despite more train clips (45 vs 38). Train WER at the
best checkpoint is 0.222 — the model fits its training clips but does
not generalise to the held-out take. The disjoint-vocabulary subset is
the likely cause: Run A's glosses recur across sentences, so each gloss
sees more examples. Distinctiveness maximisation, as specified, traded
acoustic learnability for sentence separability. Closed-set decoding
recovers part of the loss (0.667, 4/10 exact) precisely because the
sentences are separable — but see the constraint disclosure below.

**Chunk-wise lookahead curve (101 sentences, Run C bidirectional model
with backward passes restricted to a sliding lookahead window).**
Implementation verified: at unlimited lookahead the chunked
reimplementation matches the standard forward to 7.6e-06 max log-prob
difference. Lookahead accounting: the stride-2 conv front-end (kernel
5, padding 2) already reads 2 input frames ahead, so L output steps =
2L+2 input frames of lookahead.

| Lookahead | Frames | Latency @30fps | Val WER | Exact |
|---|---|---|---|---|
| L=0 steps | 2 | 67 ms | 2.682 | 0/98 |
| L=2 steps | 6 | 200 ms | 0.619 | 13/98 |
| L=5 steps | 12 | 400 ms | 0.551 | 15/98 |
| L=10 steps | 22 | 733 ms | 0.526 | 19/98 |
| L=20 steps | 42 | 1400 ms | 0.511 | 18/98 |
| Full clip (offline) | — | — | 0.409 | 38/98 |
| Unidirectional Run B (true streaming) | 2 (conv only) | 67 ms | 0.832 | 0/98 |

Notes on this table:
- L=0 is degenerate (WER 2.682): the backward state at each step is
  computed from a single frame with zero initial state, which the
  trained model never saw. Zero-lookahead chunked BiGRU is not viable;
  the honest zero-lookahead endpoint is the unidirectional model
  (0.832). Even 200 ms of lookahead (L=2) beats pure streaming by
  0.21 WER, and the curve flattens after ~700 ms, leaving a ~0.10 WER
  gap to full offline.
- Full-clip row: the chunked reimplementation gives 0.409/38; the
  standard batched evaluation of the same checkpoint gives 0.398/37
  (Run C). The 3-edit difference is float accumulation order
  (single-clip vs batched inference), not a model difference.
  Single-clip inference — how a demo actually runs — is the 0.409/38
  figure.
- Compute cost is not the bottleneck: single-clip forward passes cost
  0.15 ms/frame (unidirectional) and 0.28 ms/frame (bidirectional) on
  this sandbox CPU. The chunked cell-loop implementation measured
  3.0–8.5 ms/frame under CPU contention; that is Python-loop overhead
  of the evaluation harness, not model cost. Lookahead waiting time
  dominates Live-mode latency. All timings are sandbox CPU, not HP.

### Video mode — bidirectional offline results

Run C checkpoint (101 sentences, full clip available), val = 98 clips:

| Decoder | Val WER | Exact |
|---|---|---|
| Greedy (batched eval, Run C) | 0.398 | 37/98 |
| Greedy (single-clip inference) | 0.409 | 38/98 |
| Closed-set (101 candidates) | 0.349 | 60/98 |
| Closed-set, length-normalised | 0.335 | 62/98 |

**Constraint disclosure (applies to every "closed" row in this
document):** closed-set decoding restricts the output to one of the
known reference sentences, scored by exact CTC forward probability. It
is sentence identification within a closed set, not open-vocabulary
recognition. It is legitimate for a demo over a fixed sentence list
and must be described that way; it does not show the system can
transcribe unseen sentences. Length normalisation (log-probability
divided by gloss count) counters CTC's bias toward short candidates.

Beam search alone did not help either model (subset: 0.788 = greedy;
Run A checkpoint: 0.633 vs greedy 0.600). The gloss bigram LM (trained
on train-split references, add-0.1 smoothing, weight 0.5 fixed a
priori) gave a small gain on the subset (0.758, 3/10). Closed-set
decoding helped most where the acoustic model is strongest (Video
mode: 37 → 62 exact), and hurt on the weakest model (Run A checkpoint:
closed 0.900 vs greedy 0.600) — constraint cannot rescue a model whose
frame posteriors are wrong.

### What this update does and does not fix

- Does: gives Live mode a measured latency–accuracy curve (200 ms
  lookahead already recovers much of the streaming loss), gives Video
  mode a strong closed-set operating point (62/98 exact), and
  quantifies the subset distinctiveness trade-off.
- Does not: close the streaming generalisation gap. The unidirectional
  model still does not generalise at 101 sentences (0.832), and the
  best-10 streaming subset (0.788 greedy) remains a feasibility demo,
  not a usable translator. The named fixes are unchanged: team
  sentence recordings (declined for Review 3, exams) and/or
  distilling/initialising the unidirectional model from the
  bidirectional one — both future work.
- Demo implication: Live mode should demo the word model (strong) plus
  sentence streaming on the subset with closed-set decoding disclosed,
  or chunk-wise at ~400–700 ms lookahead; Video mode can demo the
  101-sentence bidirectional model with closed-set decoding over the
  known sentence list.
