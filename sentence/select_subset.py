"""Select the best-10 sentence subset for the streaming demo.

Selection criteria (documented for RESULTS.md):
  Eligibility:
    - >= 5 usable clips (after the pipeline quality filters: T <= 300
      frames, <= 60% no-hand frames), so the 80/20 split leaves >= 4
      train clips and >= 1 val clip per sentence.
    - gloss-sequence length 2-4 (CTC alignment is easier and the demo
      sentences stay readable; 1-gloss sentences are trivial, 5+ are
      long for ~5 training clips).
  Greedy maximisation over the eligible pool, one sentence at a time:
    score = usable_clips
            + 0.75 * (glosses not yet covered by the selected set)
            - 2.0  * (mean Jaccard overlap of gloss sets with selected)
            - 0.25 * (1 if gloss row is flagged needs_review else 0)
  i.e. training-clip count first, then gloss distinctiveness/coverage,
  with a small preference for gloss rows that need no sign-off debate.
  The near-duplicate pair S047/S050 cannot both win: Jaccard overlap
  penalises the second one.

Output: subset.json + a printed audit table.
"""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent


def usable_counts():
    lm = BASE / "landmarks"
    usable = Counter()
    for r in csv.DictReader(open(BASE / "manifest.csv", encoding="utf-8")):
        sid = r["sentence_id"].strip()
        p = lm / r["clip"].strip()
        if not p.exists():
            continue
        if np.load(p, mmap_mode="r").shape[0] > 300:
            continue
        h = np.load(p.with_name(p.stem + "_hands_present.npy"))
        if 1 - h.any(axis=1).mean() > 0.6:
            continue
        usable[sid] += 1
    return usable


def main():
    gloss = {r["sentence_id"].strip(): r
             for r in csv.DictReader(open(BASE / "gloss_map.csv", encoding="utf-8"))}
    usable = usable_counts()

    def glosses(sid):
        return gloss[sid]["gloss_sequence"].split()

    eligible = [sid for sid in gloss
                if usable[sid] >= 5 and 2 <= len(glosses(sid)) <= 4]
    print(f"eligible sentences (>=5 usable clips, 2-4 glosses): {len(eligible)}")

    selected = []
    covered = set()
    audit = []
    for step in range(10):
        best, best_score, best_parts = None, None, None
        for sid in eligible:
            if sid in selected:
                continue
            gset = set(glosses(sid))
            new_glosses = len(gset - covered)
            if selected:
                jac = [len(gset & set(glosses(s))) / len(gset | set(glosses(s)))
                       for s in selected]
                mean_jac = sum(jac) / len(jac)
            else:
                mean_jac = 0.0
            review = 1 if gloss[sid]["needs_review"].strip().lower() == "yes" else 0
            score = usable[sid] + 0.75 * new_glosses - 2.0 * mean_jac - 0.25 * review
            if best_score is None or score > best_score:
                best, best_score = sid, score
                best_parts = (usable[sid], new_glosses, round(mean_jac, 3), review)
        selected.append(best)
        covered |= set(glosses(best))
        audit.append((step + 1, best, best_parts, round(best_score, 3)))
        print(f"pick {step+1:2d}: {best}  score={best_score:.3f}  "
              f"(clips={best_parts[0]}, new_glosses={best_parts[1]}, "
              f"mean_jaccard={best_parts[2]}, needs_review={best_parts[3]})  "
              f"{gloss[best]['gloss_sequence']}  | {gloss[best]['english']}")

    def split_counts(n):
        n_val = max(1, round(n * 0.2)) if n > 1 else 0
        return n - n_val, n_val

    total_train = total_val = 0
    rows = []
    for sid in selected:
        tr, va = split_counts(usable[sid])
        total_train += tr
        total_val += va
        rows.append({
            "sentence_id": sid,
            "english": gloss[sid]["english"],
            "gloss_sequence": gloss[sid]["gloss_sequence"],
            "usable_clips": usable[sid],
            "train_clips": tr,
            "val_clips": va,
            "needs_review": gloss[sid]["needs_review"],
            "review_reason": gloss[sid]["review_reason"],
        })
    vocab = sorted({g for sid in selected for g in glosses(sid)})
    print(f"\nsubset: {len(selected)} sentences, {total_train} train / {total_val} val clips, "
          f"{len(vocab)}-gloss vocab")
    print("gloss vocab:", " ".join(vocab))
    out = {"selected": selected, "rows": rows, "vocab": vocab,
           "audit": [{"pick": a[0], "sentence_id": a[1],
                      "clips": a[2][0], "new_glosses": a[2][1],
                      "mean_jaccard": a[2][2], "needs_review": a[2][3],
                      "score": a[3]} for a in audit],
           "total_train": total_train, "total_val": total_val}
    (BASE / "subset.json").write_text(json.dumps(out, indent=2))
    print("wrote subset.json")


if __name__ == "__main__":
    main()
