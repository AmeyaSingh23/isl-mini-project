"""English sentence labels -> draft ISL gloss sequences.

Rules (draft, for Ameya's review — see GLOSS_NOTES.md):
  - lowercase, strip punctuation
  - drop articles (a/an/the) and be-verbs (is/am/are/was/were/be/been/being)
  - drop pure auxiliaries (do/does/did/will/would/shall/should/may/might/must)
    and perfect have/has/had; KEEP 'can' as CAN (ability is signed in ISL)
  - negation (not/no/never) -> moved to sentence end as NOT/NO/NEVER
  - wh-words (what/where/when/why/who/how/which) -> moved to sentence end
  - time words (today/tomorrow/yesterday/now/morning/evening/night/daily)
    -> moved to sentence front
  - everything else kept in order, uppercased as glosses
Manual OVERRIDES below win over the rules. Every sentence where a rule
changed word order or dropped a non-function word is flagged in the
output CSV column 'needs_review'.

Input:  a CSV with columns sentence_id, english (produced by
        inspect_dataset.py from the ISL-CSLTR label file)
Output: gloss_map.csv with sentence_id, english, gloss_sequence,
        needs_review, review_reason
"""

import csv
import re
import sys
from pathlib import Path

DROP = {
    "a", "an", "the",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "will", "would", "shall", "should",
    "may", "might", "must", "have", "has", "had",
    "to",  # infinitival 'to' is not signed; flag if it was directional
}
NEGATION = {"not", "no", "never", "n't"}
WH = {"what", "where", "when", "why", "who", "how", "which", "whom", "whose"}
TIME = {"today", "tomorrow", "yesterday", "now", "morning", "evening",
        "night", "daily", "tonight", "afternoon"}

# sentence_id -> gloss sequence (space separated). Filled after eyeballing
# the rule output; overrides always win and clear the review flag only if
# the reason says so.
OVERRIDES = {}


def tokenise(sentence: str):
    s = sentence.strip().lower()
    s = s.replace("n't", " not").replace("'re", " are").replace("'s", " is")
    s = s.replace("'m", " am").replace("'ll", " will").replace("'ve", " have")
    s = re.sub(r"[^a-z0-9\s-]", " ", s)
    return [t for t in s.split() if t]


def convert(sentence: str):
    """Return (gloss_tokens, reasons list)."""
    toks = tokenise(sentence)
    reasons = []
    kept = []
    for t in toks:
        if t in DROP:
            reasons.append(f"dropped '{t}'")
        else:
            kept.append(t)
    # time words to front
    times = [t for t in kept if t in TIME]
    rest = [t for t in kept if t not in TIME]
    if times and kept.index(times[0]) != 0:
        reasons.append("time word moved to front")
    kept = times + rest
    # wh-words to end
    whs = [t for t in kept if t in WH]
    if whs:
        kept = [t for t in kept if t not in WH] + whs
        reasons.append("wh-word moved to end")
    # negation to end (after wh handling, negation goes last)
    negs = [t for t in kept if t in NEGATION]
    if negs:
        kept = [t for t in kept if t not in NEGATION] + negs
        reasons.append("negation moved to end")
    glosses = [t.upper() for t in kept]
    return glosses, reasons


def main():
    in_csv = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sentences.csv")
    out_csv = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("gloss_map.csv")
    rows = list(csv.DictReader(open(in_csv, newline="", encoding="utf-8")))
    print(f"input sentences: {len(rows)}")
    vocab = set()
    out_rows = []
    for r in rows:
        sid = r["sentence_id"].strip()
        eng = r["english"].strip()
        if sid in OVERRIDES:
            gloss = OVERRIDES[sid].split()
            reasons = ["manual override"]
            review = "no"
        else:
            gloss, reasons = convert(eng)
            review = "yes" if reasons else "no"
        vocab.update(gloss)
        out_rows.append({
            "sentence_id": sid,
            "english": eng,
            "gloss_sequence": " ".join(gloss),
            "needs_review": review,
            "review_reason": "; ".join(sorted(set(reasons))),
        })
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {out_csv}: {len(out_rows)} sentences, gloss vocab {len(vocab)}")
    print("vocab:", " ".join(sorted(vocab)))
    n_review = sum(1 for r in out_rows if r["needs_review"] == "yes")
    print(f"flagged for review: {n_review}")


if __name__ == "__main__":
    main()
