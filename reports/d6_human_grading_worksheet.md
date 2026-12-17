# D6 Human Grading Worksheet

Status: **complete** — eight genuine author accuracy scores are recorded below.

Author instructions: score **accuracy only**, using the rubric bands in `prompts/judge_rubric.txt` and the question plus actual answer below. Scores are genuine author integers 1-5; judge scores are shown only for later comparison. Do not copy the judge score or use another automated judge. `(not supplied)` means the author did not provide a written reason.

Deterministic sample rule: Sort all 16 question IDs ascending, split by D4 threshold outcome, take the first 4 Answered and the first 4 Refused; if either stratum has fewer than 4, fill the remaining slots from the other stratum in ascending ID order. This fixes the 8-answer sample deterministically and preserves an Answer/Refusal spread where the data permits it.

| # | Question ID | Question | D4 outcome | Actual answer | Judge accuracy (for reference only) | Author accuracy (1-5) | Author reason |
|---|---|---|---|---|---|---|---|
| 1 | Q01 | I never received the paneer roll I paid for, can I get compensated? | Refused | I don't have information about that. Please contact support. | 1 | 1 | (not supplied) |
| 2 | Q02 | How long until my cancelled order's money comes back? | Refused | I don't have information about that. Please contact support. | 1 | 1 | (not supplied) |
| 3 | Q03 | The restaurant already started cooking and I cancelled, what do I get back? | Refused | I don't have information about that. Please contact support. | 1 | 1 | (not supplied) |
| 4 | Q04 | My food came 40 minutes later than promised, do I get anything? | Refused | I don't have information about that. Please contact support. | 1 | 1 | (not supplied) |
| 5 | Q05 | The delivery partner is not picking up calls | Answered | ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000. | 1 | 1 | (not supplied) |
| 6 | Q09 | How can I change the mobile number linked to my profile? | Answered | ZPOL-AC-02: Changing the registered phone number requires an OTP sent to both the old and the new number. | 5 | 5 | (not supplied) |
| 7 | Q12 | I have two coupon codes, can both be applied to one order? | Answered | ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed. | 5 | 5 | (not supplied) |
| 8 | Q13 | What does ZPOL-GC-04 say? | Answered | ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash. | 5 | 5 | (not supplied) |

## Human-vs-judge comparison (all 8)

| Question ID | Human accuracy | Judge accuracy | Absolute difference |
|---|---|---|---|
| Q01 | 1 | 1 | 0 |
| Q02 | 1 | 1 | 0 |
| Q03 | 1 | 1 | 0 |
| Q04 | 1 | 1 | 0 |
| Q05 | 1 | 1 | 0 |
| Q09 | 5 | 5 | 0 |
| Q12 | 5 | 5 | 0 |
| Q13 | 5 | 5 | 0 |

MAE = `0.000000`; within-one share = `1.000000`.
Author score input: `C:\Users\khira\OneDrive\Documents\Default Project\reports\d6_author_scores.json`.
