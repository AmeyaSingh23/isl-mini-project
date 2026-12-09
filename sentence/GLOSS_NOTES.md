# Gloss notes — dataset glosses used, draft for Ameya's sign-off

## What changed vs the original plan

The ISL-CSLTR corpus ships its own gloss annotation
(`corpus_csv_files/ISL Corpus sign glosses.csv`: Sentence -> SIGN
GLOSSES). That annotation describes what the signers actually signed,
so **`gloss_map.csv` uses the dataset glosses as primary**. The
rule-based conversion in `make_gloss_map.py` is kept only as a
cross-check: sentences where the two disagree are flagged
`needs_review=yes` in `gloss_map.csv` with the rule-based version shown.

## Cleaning applied to dataset glosses (all flagged in the CSV)

- Punctuation stripped (commas in two-part sentences).
- Typo fixed: `CONGRATULATIIONS` -> `CONGRATULATIONS` (S007).
- Token normalisation so one sign is not two vocab entries:
  `DONOT`/`DONT` -> `DO NOT` (S010, S011, S012, S047, S050, S064),
  `(AGE)` -> `AGE` (S031).
- `XXXXXXXX` kept as-is (S031 age, S062 name): it is the annotation's
  placeholder for a fingerspelled name/number. CTC treats it as one
  gloss token; in a real system this slot is fingerspelling.

## Where dataset gloss and rules disagree (64 of 101 flagged)

Main patterns, all visible in `review_reason`:
- Negation: dataset keeps `DO NOT` at the front (S010-S015); the rules
  moved NOT to the end. Dataset wins — it reflects the signing.
- Time words: dataset keeps `TODAY` at the end (S001 YOU FREE TODAY);
  the rules fronted it. Dataset wins.
- Dropped auxiliaries: dataset drops CAN/COULD in questions
  (S004 I HELP YOU, S005 YOU REPEAT PLEASE, S008 YOU PLEASE TALK
  SLOWER); the rules kept CAN. Dataset wins.
- Morphology: dataset uses base forms (HIDE not HIDING, S002) and
  YOU for YOUR (S006 COMB YOU HAIR).

## Remaining judgement calls for Ameya

1. Two near-duplicate sentences: S047 `i do not agree` and S050
   `i dont agree` (S050 has only 1 video). Both kept; consider dropping
   S050 from training if it behaves oddly.
2. S031 `i am (age)` -> `I AGE`: the age number itself is not in the
   gloss. Fine for feasibility; note it in the report.
3. S062 `my name is xxxxxxxx` -> `MY NAME XXXXXXXX`: same placeholder
   situation.
4. Glosses containing function words (A, THE, IS, AM, BE, TO, OF, BY,
   IN, INTO, ON, WITH, FROM) are flagged. They are in the dataset
   annotation, so they were presumably signed or are annotation
   artefacts — worth a spot check against the videos before Review 3.

## How to change a gloss

Edit `OVERRIDES` in `make_gloss_map.py` only if re-deriving from rules;
for dataset-gloss edits, edit the cleaning in `build_manifest.py`
(`TYPO_FIXES` / `TOKEN_FIXES`) or post-edit `gloss_map.csv` and note it
here. After any gloss change, retrain — the model learns this file.
