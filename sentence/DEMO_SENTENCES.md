# Demo sentences — for Ameya's sign-off

The 10 sentences selected for the Live-mode sentence demo
(select_subset.py; criteria and full audit in RESULTS.md, Run D
section). Gloss sequences and English renderings come from
gloss_map.csv (the corpus's own gloss annotations; dataset wins where
the rule-based cross-check differs).

**What sign-off means here:** confirm each English rendering is what
the gloss sequence should display as, especially the four rows flagged
`needs_review`. Signing itself follows the gloss sequence (ISL word
order), not the English order.

| # | ID | English (display) | Gloss sequence (sign in this order) | Review flag |
|---|---|---|---|---|
| 1 | S051 | i enjoyed a lot | I ENJOYED A LOT | **yes** — rule-based differs (I ENJOYED LOT); gloss keeps function word A |
| 2 | S068 | serve the food | SERVE FOOD | no |
| 3 | S022 | he she is my friend | HE SHE MY FRIEND | no |
| 4 | S061 | let him take time | LET HIM TAKE TIME | no |
| 5 | S073 | thank you so much | THANK YOU SO MUCH | no |
| 6 | S012 | do not hurt me | DO NOT HURT ME | **yes** — DONOT normalised to DO NOT; rule-based differs (HURT ME NOT) |
| 7 | S087 | what is your phone number | WHAT YOUR PHONE NUMBER | **yes** — rule-based differs (YOUR PHONE NUMBER WHAT) |
| 8 | S070 | speak softly | SPEAK SOFTLY | no |
| 9 | S017 | go and sleep | GO SLEEP | **yes** — rule-based differs (GO AND SLEEP) |
| 10 | S075 | This place is beautiful | THIS PLACE BEAUTIFUL | no |

## How the current model does on these (held-out val clips, 1 per sentence)

Streaming model `models/best_ctc_stream10.pt`, sandbox val split.
"Closed-ln" = closed-set decoding restricted to these 10 sentences,
length-normalised (constraint disclosed in RESULTS.md).

| ID | Greedy decode | Closed-ln decode | Exact (closed-ln) |
|---|---|---|---|
| S051 | THIS ENJOYED A LOT | I ENJOYED A LOT | yes |
| S068 | SERVE FOOD | SERVE FOOD | yes |
| S022 | SERVE PLACE BEAUTIFUL | THIS PLACE BEAUTIFUL | no |
| S061 | GO ENJOYED A LOT | I ENJOYED A LOT | no |
| S073 | LET SLEEP | GO SLEEP | no |
| S012 | SERVE FOOD | SERVE FOOD | no |
| S087 | THANK ENJOYED A | I ENJOYED A LOT | no |
| S070 | SERVE FOOD | SERVE FOOD | no |
| S017 | I SLEEP | GO SLEEP | yes |
| S075 | THIS ENJOYED A | THIS PLACE BEAUTIFUL | yes |

Totals: greedy WER 0.788 (1/10 exact); closed-ln WER 0.667 (4/10
exact). These are held-out ISL-CSLTR takes, not team signers — live
demo accuracy on a new signer is unverified until tested on the HP.
