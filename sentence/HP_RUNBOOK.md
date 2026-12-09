# HP runbook — reproduce the sentence (CTC) pipeline on the HP laptop

Everything below runs on Ameya's HP (PowerShell, Antigravity). The
sandbox run produced the reference numbers in RESULTS.md; this runbook
reproduces them on the HP so the demo machine is verified end-to-end.
**No HP results are claimed here — they exist only after these commands
are run and their output pasted back.**

## 0. Get the files

Copy from the sandbox deliverables (`~/workspace/isl-sentences/`) into
the repo folder `C:\Main\bms projects\isl - mini project`:
- `isl_features.py`, `extract_sent_landmarks.py`, `make_gloss_map.py`,
  `train_ctc_sent.py`, `gloss_map.csv`, `manifest.csv`, `sentences.csv`
- Optionally copy the whole `landmarks\` folder to
  `C:\isl-data\isl-csltr-landmarks` to skip step 2 (extraction).

## 1. Dataset (only if re-extracting)

Download ISL-CSLTR (Mendeley DOI 10.17632/kcmpdxky7p.1, file
`ISL_CSLRT_Corpus.zip`, ~8.9 GB) to `C:\isl-data\isl-csltr\` and unzip
there. Then check the layout:

```powershell
Get-ChildItem C:\isl-data\isl-csltr -Recurse -File | Group-Object Extension
```

**Warning — partial clips:** `Videos_Sentence_Level` contains 687 mp4s,
but only 492 are full sentence takes (1920x1080). The other 195 are
240x320 truncated partials (verified: a 25-frame partial's wrist
trajectory matches the first 25 frames of its full take, r=0.99).
Training on them poisons CTC. `manifest.csv` (built from the corpus's
own `ISL_CSLRT_Corpus details.xlsx`) lists exactly the 492 full takes —
always train from the manifest, never from a folder scan.

## 2. Extract landmarks (skip if landmarks were copied)

```powershell
cd "C:\Main\bms projects\isl - mini project"
python extract_sent_landmarks.py --input-dir C:\isl-data\isl-csltr\<video-folder> --output-dir C:\isl-data\isl-csltr-landmarks --model holistic_landmarker.task
```

Expect one `.npy` + one `_hands_present.npy` per video. Verify:

```powershell
(Get-ChildItem C:\isl-data\isl-csltr-landmarks -Recurse -Filter *.npy | Where-Object Name -notlike '*_hands_present.npy').Count
```

## 3. Train the 10-sentence checkpoint

```powershell
python train_ctc_sent.py --landmarks-dir C:\isl-data\isl-csltr-landmarks --manifest manifest.csv --gloss-map gloss_map.csv --sentences 10 --epochs 600 --lr 0.002 --enrich --conv-front --trim --augment-after 200 --out best_ctc_sent10.pt
```

## 4. Train the 101-sentence model

```powershell
python train_ctc_sent.py --landmarks-dir C:\isl-data\isl-csltr-landmarks --manifest manifest.csv --gloss-map gloss_map.csv --sentences 101 --epochs 400 --lr 0.002 --enrich --conv-front --trim --augment-after 100 --out best_ctc_sent100.pt
```

Flag meanings: `--enrich` adds wrist-to-face + velocity features inside
the model (same fix as the word model); `--conv-front` halves the time
axis with a stride-2 conv so CTC aligns more easily; `--trim` cuts idle
no-hand frames at clip ends; `--augment-after N` trains clean first so
CTC alignments form, then turns augmentation on. The best checkpoint is
saved by val WER automatically — late epochs overfit, so use the saved
best, not the final epoch.

## 5. What to paste back

- The `train clips / val clips` lines and gloss vocab size
- The epoch lines around the best val WER
- The `FINAL best-checkpoint val WER` line and the 10 sample decodes

Compare against RESULTS.md: WER should land in the same range (exact
equality is not expected — CPU nondeterminism and library versions
differ slightly).

## 6. Best-10 subset + decoding modes (added 2026-12-03 evening)

Copy the new files too: `select_subset.py`, `decode_sent.py`,
`chunkwise_eval.py`, `subset.json`, `DEMO_SENTENCES.md`. The subset
sentence list (chosen by select_subset.py; see RESULTS.md Run D):

```powershell
python select_subset.py
python train_ctc_sent.py --landmarks-dir C:\isl-data\isl-csltr-landmarks --manifest manifest.csv --gloss-map gloss_map.csv --sentence-ids S051,S068,S022,S061,S073,S012,S087,S070,S017,S075 --epochs 600 --lr 0.002 --enrich --conv-front --trim --augment-after 200 --out best_ctc_stream10.pt
```

Decoding comparison (greedy / beam / beam+LM / closed-set; the
closed-set constraint must be disclosed if used in the demo):

```powershell
python decode_sent.py --model best_ctc_stream10.pt
python decode_sent.py --model best_ctc_sent100_bigru.pt --closed-only
```

Chunk-wise latency–WER curve (Live mode lookahead sweep on the
bidirectional checkpoint):

```powershell
python chunkwise_eval.py
```

Sandbox reference numbers (RESULTS.md, 2026-12-03 evening section):
subset streaming greedy WER 0.788 (1/10 exact), closed-set
length-normalised 0.667 (4/10); chunk-wise 200 ms lookahead WER 0.619,
400 ms 0.551, 733 ms 0.526, full offline 0.398–0.409; Video-mode
closed-set 0.335 (62/98 exact). HP numbers will differ slightly;
paste back the decoder tables and the chunk-wise table.
