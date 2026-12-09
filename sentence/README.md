# ISL sentence stage (GRU-CTC)

Continuous sentence recognition over MediaPipe landmarks: 153-float
features -> GRU-CTC -> ISL gloss sequence -> English rendering.
Dataset: ISL-CSLTR (101 sentences; 492 full takes used, 195 truncated
partials excluded via manifest.csv). Results and honest limitations:
RESULTS.md. Gloss decisions: GLOSS_NOTES.md (draft, pending sign-off).

## Demo (from repo root)

```powershell
python sentence/sentence_demo.py --self-test
python sentence/sentence_demo.py --npy sentence/samples/S005.npy
python sentence/sentence_demo.py --model sentence/models/best_ctc_sent100_bigru.pt --landmarker holistic_landmarker.task --save-dir C:/isl-data/sent-rehearsal
```

On-screen decoding is demo-list (closed-set) over 10 known sentences
and is labelled as such; the terminal prints the open greedy decode.
Video-mode reference: WER 0.398, 37/98 exact (RESULTS.md).

## Reproduce training

Landmarks are not in this folder (45 MB, regenerable): download
ISL-CSLTR (Mendeley DOI 10.17632/kcmpdxky7p.1), then follow
HP_RUNBOOK.md (extract_sent_landmarks.py -> train_ctc_sent.py ->
decode_sent.py / chunkwise_eval.py).
