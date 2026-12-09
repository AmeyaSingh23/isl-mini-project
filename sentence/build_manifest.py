"""Build sentences.csv, gloss_map.csv, manifest.csv from the ISL-CSLTR corpus.

- Sentences + glosses come from the dataset's own 'ISL Corpus sign glosses.csv'
  (the annotation of what was actually signed). Glosses are cleaned only
  for punctuation and one obvious typo (flagged).
- My rule-based conversion (make_gloss_map.convert) is run as a cross-check;
  sentences where it disagrees with the dataset gloss are flagged
  needs_review=yes with both versions shown.
- manifest.csv comes from 'ISL_CSLRT_Corpus details.xlsx' file locations,
  cross-checked against a folder scan of Videos_Sentence_Level.
"""

import csv
import re
import sys
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).parent))
from make_gloss_map import convert

ROOT = Path("data/unzipped/ISL_CSLRT_Corpus")
TYPO_FIXES = {"CONGRATULATIIONS": "CONGRATULATIONS"}
# token-level normalisations so the same sign is not two vocab entries
TOKEN_FIXES = {"DONOT": ["DO", "NOT"], "DONT": ["DO", "NOT"], "(AGE)": ["AGE"]}


def clean_gloss(raw: str):
    toks = []
    notes = []
    for t in raw.replace(",", " ").split():
        t = t.strip().upper().strip(".")
        if not t:
            continue
        if t in TYPO_FIXES:
            notes.append(f"typo fixed {t}->{TYPO_FIXES[t]}")
            t = TYPO_FIXES[t]
        if t in TOKEN_FIXES:
            notes.append(f"token normalised {t}->{' '.join(TOKEN_FIXES[t])}")
            toks.extend(TOKEN_FIXES[t])
            continue
        toks.append(t)
    if "XXXXXXXX" in toks:
        notes.append("XXXXXXXX is a name/number placeholder in the annotation")
    return toks, notes


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def main():
    gloss_csv = ROOT / "corpus_csv_files" / "ISL Corpus sign glosses.csv"
    rows = [r for r in csv.reader(open(gloss_csv, encoding="utf-8", errors="replace")) if len(r) >= 2]
    header, data = rows[0], rows[1:]
    print(f"gloss csv: header={header}, sentences={len(data)}")

    sentences = []          # (sid, english)
    gloss_map_rows = []
    sent_to_sid = {}
    vocab = set()
    for i, (eng, gloss_raw) in enumerate(data, 1):
        sid = f"S{i:03d}"
        eng = eng.strip()
        sent_to_sid[norm_key(eng)] = sid
        sentences.append((sid, eng))
        gloss, notes = clean_gloss(gloss_raw)
        vocab.update(gloss)
        rule_gloss, _ = convert(eng)
        reasons = list(notes)
        review = "no"
        if rule_gloss != gloss:
            review = "yes"
            reasons.append(f"rule-based differs: {' '.join(rule_gloss)}")
        func = [g for g in gloss if g in {"A", "AN", "THE", "IS", "AM", "ARE"}]
        if func:
            review = "yes"
            reasons.append(f"gloss keeps function word(s): {' '.join(func)}")
        gloss_map_rows.append({
            "sentence_id": sid,
            "english": eng,
            "gloss_sequence": " ".join(gloss),
            "needs_review": review,
            "review_reason": "; ".join(reasons),
        })

    with open("sentences.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sentence_id", "english"])
        w.writerows(sentences)
    with open("gloss_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gloss_map_rows[0].keys()))
        w.writeheader()
        w.writerows(gloss_map_rows)
    print(f"sentences.csv + gloss_map.csv written; gloss vocab={len(vocab)}")
    print("vocab:", " ".join(sorted(vocab)))
    print(f"flagged for review: {sum(1 for r in gloss_map_rows if r['needs_review']=='yes')}")

    # manifest from xlsx
    wb = openpyxl.load_workbook(ROOT / "corpus_csv_files" / "ISL_CSLRT_Corpus details.xlsx", read_only=True)
    manifest = []
    unmatched = []
    for sheet in wb.sheetnames:
        ws = wb[sheet]
        rows_x = list(ws.iter_rows(values_only=True))
        if not rows_x or rows_x[0][0] != "Sentences":
            continue
        for sent, loc in rows_x[1:]:
            if not sent or not loc:
                continue
            sid = sent_to_sid.get(norm_key(str(sent)))
            if sid is None:
                unmatched.append(sent)
                continue
            rel = str(loc).replace("\\", "/")
            marker = "Videos_Sentence_Level/"
            rel = rel[rel.index(marker) + len(marker):] if marker in rel else rel
            manifest.append((rel, sid))
    print(f"manifest rows from xlsx: {len(manifest)}, unmatched sentences: {unmatched[:5]}")

    # cross-check with folder scan
    vids = sorted(set(list((ROOT / "Videos_Sentence_Level").rglob("*.mp4")) +
                      list((ROOT / "Videos_Sentence_Level").rglob("*.MP4"))))
    on_disk = {str(v.relative_to(ROOT / "Videos_Sentence_Level")) for v in vids}
    in_manifest = {m[0] for m in manifest}
    print(f"videos on disk: {len(on_disk)}; in manifest: {len(in_manifest)}")
    print(f"on disk not in manifest: {sorted(on_disk - in_manifest)[:10]}")
    print(f"in manifest not on disk: {sorted(in_manifest - on_disk)[:10]}")

    # IMPORTANT (found 2026-12-03): the 195 videos on disk but NOT in the
    # xlsx are 240x320 truncated partial exports (verified: wrist
    # trajectory of a 25-frame partial matches the first 25 frames of its
    # full take at r=0.99). The xlsx lists exactly the 492 full-resolution
    # (1920x1080) sentence takes. Training on the partials poisons CTC
    # (3-gloss labels on 1-second clips). Manifest = xlsx rows ONLY.
    extra = 0
    manifest.sort()
    with open("manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "sentence_id"])
        w.writerows([(Path(m[0]).with_suffix(".npy").as_posix(), m[1]) for m in manifest])
    print(f"manifest.csv written: {len(manifest)} clips (xlsx + {extra} from folder scan)")

    from collections import Counter
    per_sid = Counter(sid for _, sid in manifest)
    print("clips per sentence:", Counter(per_sid.values()))
    missing_sents = [sid for sid, _ in sentences if per_sid[sid] == 0]
    print("sentences with no clips:", missing_sents)


if __name__ == "__main__":
    main()
