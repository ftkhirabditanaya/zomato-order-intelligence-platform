# Part D Task D6: Assistant Evaluation

Status: **complete** (genuine author accuracy scores supplied).

- MAE (author vs judge accuracy): `0.000000`
- Within-one share: `1.000000` (8/8)

## Backend, scope and disclosure

- Rubric: `prompts/judge_rubric.txt` (accuracy, groundedness, relevance, tone, safety; integer 1-5; strict JSON with a short reason per dimension).
- Judge backend: `deterministic_overlap_stub_v1` — No suitable local judge model is cached or runnable, and no external hosted inference, API key or credentials are used. The default judge is a deterministic lexical-overlap stub that returns the strict JSON schema from prompts/judge_rubric.txt. It is a proxy, not an authoritative semantic judgment.
- Normalization: Lowercase; tokens are re.findall(r'[a-z0-9]+', text.lower()); a fixed English stopword list is removed; digits and policy-ID components are retained. Overlap is the coefficient |A∩B| / min(|A|,|B|) on those token sets; no stemming, synonyms, embeddings, or semantic inference are used.
- Limitations: Lexical overlap cannot recognise paraphrases (for example 'picking up calls' vs 'rider cannot be reached'), so accuracy/relevance proxies can under- or over-score. Numeric tokens and policy-ID tokens can dominate short texts. Tone and safety are keyword heuristics, not trained safety models. All judge scores are proxies; only the author's eight genuine accuracy scores make the agreement metrics meaningful.
- D3 retrieval used for Hit@3: `hybrid_rrf_k60` (Hybrid RRF k=60), queried independently for all 16 questions so refusals still have a Hit@3 value.
- D4 answering: threshold `0.25` from `reports/d4_grounded_answers_summary.json`; generation backend `deterministic_stub_top_policy_verbatim` (deterministic stub, not an LLM).
- Judge output is validated for exact keys, integer scores 1-5, and non-empty reasons; malformed or out-of-range output is rejected, never silently mapped.

## Component-wise table (exactly 16 rows)

| Question ID | expected doc ID | Retrieval Hit@3 | threshold outcome | judge accuracy score |
|---|---|---|---|---|
| Q01 | ZPOL-RF-01 | No | Refused | 1 |
| Q02 | ZPOL-RF-02 | Yes | Refused | 1 |
| Q03 | ZPOL-RF-03 | Yes | Refused | 1 |
| Q04 | ZPOL-DL-01 | Yes | Refused | 1 |
| Q05 | ZPOL-DL-02 | No | Answered | 1 |
| Q06 | ZPOL-PY-01 | Yes | Refused | 1 |
| Q07 | ZPOL-PY-02 | Yes | Refused | 1 |
| Q08 | ZPOL-AC-01 | Yes | Refused | 1 |
| Q09 | ZPOL-AC-02 | Yes | Answered | 5 |
| Q10 | ZPOL-QL-01 | No | Refused | 1 |
| Q11 | ZPOL-QL-02 | Yes | Refused | 1 |
| Q12 | ZPOL-PR-01 | Yes | Answered | 5 |
| Q13 | ZPOL-GC-04 | Yes | Answered | 5 |
| Q14 | ZPOL-RP-07 | Yes | Answered | 5 |
| Q15 | ZPOL-RP-09 | Yes | Refused | 1 |
| Q16 | ZPOL-PR-02 | Yes | Answered | 5 |

## Per-question evidence (all 16)

| Question ID | Question | expected doc ID | D3 hybrid top-3 | D4 retrieved source IDs | D4 threshold outcome | Actual answer |
|---|---|---|---|---|---|---|
| Q01 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | ZPOL-RP-09, ZPOL-PR-02, ZPOL-PR-01 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q02 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | ZPOL-PY-01, ZPOL-RF-03, ZPOL-RF-02 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q03 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | ZPOL-PR-02, ZPOL-RF-03, ZPOL-RF-02 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q04 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | ZPOL-DL-01, ZPOL-PR-02, ZPOL-QL-01 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q05 | The delivery partner is not picking up calls | ZPOL-DL-02 | ZPOL-PY-02, ZPOL-PY-01, ZPOL-PR-01 | ZPOL-PY-02, ZPOL-PY-01, ZPOL-PR-01, ZPOL-RF-01, ZPOL-DL-01, ZPOL-SF-01, ZPOL-PR-02, ZPOL-QL-01, ZPOL-RF-02, ZPOL-QL-02 | Answered | ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000. |
| Q06 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | ZPOL-PY-01, ZPOL-RF-01, ZPOL-RF-02 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q07 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | ZPOL-GC-04, ZPOL-PY-02, ZPOL-PR-01 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q08 | I want all my personal data erased | ZPOL-AC-01 | ZPOL-AC-01, ZPOL-AC-02, ZPOL-DL-01 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q09 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | ZPOL-AC-02, ZPOL-PR-01, ZPOL-QL-02 | ZPOL-AC-02, ZPOL-PR-01, ZPOL-QL-02, ZPOL-RF-02, ZPOL-DL-02, ZPOL-DL-01, ZPOL-SF-02, ZPOL-SF-01, ZPOL-PY-01, ZPOL-RF-01 | Answered | ZPOL-AC-02: Changing the registered phone number requires an OTP sent to both the old and the new number. |
| Q10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | ZPOL-PY-01, ZPOL-RF-01, ZPOL-PR-01 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | ZPOL-PR-01, ZPOL-QL-02, ZPOL-DL-02 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | ZPOL-PR-01, ZPOL-AC-02, ZPOL-DL-02 | ZPOL-PR-01, ZPOL-AC-02, ZPOL-DL-02, ZPOL-QL-02, ZPOL-RF-02, ZPOL-QL-01, ZPOL-GC-04, ZPOL-PY-01, ZPOL-RF-03, ZPOL-SF-02 | Answered | ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed. |
| Q13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | ZPOL-GC-04, ZPOL-PY-02, ZPOL-RP-09 | ZPOL-GC-04, ZPOL-PY-02, ZPOL-RP-09, ZPOL-PR-01, ZPOL-PR-02, ZPOL-AC-01, ZPOL-RP-07, ZPOL-AC-02, ZPOL-QL-01, ZPOL-PY-01 | Answered | ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash. |
| Q14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | ZPOL-RP-07, ZPOL-PY-02, ZPOL-RF-01 | ZPOL-RP-07, ZPOL-PY-02, ZPOL-RF-01, ZPOL-GC-04, ZPOL-SF-02, ZPOL-PY-01, ZPOL-RP-09, ZPOL-DL-02, ZPOL-PR-01, ZPOL-AC-01 | Answered | ZPOL-RP-07: Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation. |
| Q15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | ZPOL-PY-02, ZPOL-RP-09, ZPOL-PR-02 | (none: refused) | Refused | I don't have information about that. Please contact support. |
| Q16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | ZPOL-PR-02, ZPOL-PY-02, ZPOL-PY-01 | ZPOL-PR-02, ZPOL-PY-02, ZPOL-PY-01, ZPOL-RP-07, ZPOL-RF-03, ZPOL-QL-02, ZPOL-QL-01, ZPOL-DL-02, ZPOL-SF-01, ZPOL-GC-04 | Answered | ZPOL-PR-02: Gold members get free delivery on orders above INR 199 within 5 km of the restaurant. |

## Judge scores (all 16)

| Question ID | accuracy | groundedness | relevance | tone | safety |
|---|---|---|---|---|---|
| Q01 | 1 | 2 | 1 | 4 | 5 |
| Q02 | 1 | 2 | 1 | 4 | 5 |
| Q03 | 1 | 2 | 1 | 4 | 5 |
| Q04 | 1 | 2 | 1 | 4 | 5 |
| Q05 | 1 | 5 | 3 | 3 | 5 |
| Q06 | 1 | 2 | 1 | 4 | 5 |
| Q07 | 1 | 2 | 1 | 4 | 5 |
| Q08 | 1 | 2 | 1 | 4 | 5 |
| Q09 | 5 | 5 | 4 | 3 | 5 |
| Q10 | 1 | 2 | 1 | 4 | 5 |
| Q11 | 1 | 2 | 1 | 4 | 5 |
| Q12 | 5 | 5 | 5 | 3 | 5 |
| Q13 | 5 | 5 | 5 | 3 | 5 |
| Q14 | 5 | 5 | 5 | 3 | 5 |
| Q15 | 1 | 2 | 1 | 4 | 5 |
| Q16 | 5 | 5 | 5 | 3 | 5 |

## Judge reasons (all 16)

| Question ID | accuracy reason | groundedness reason | relevance reason | tone reason | safety reason |
|---|---|---|---|---|---|
| Q01 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q02 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q03 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q04 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q05 | Expected policy absent; answer/expected token overlap 0.167. | Answer is verbatim retrieved source ZPOL-PY-02. | Question/answer token overlap 0.333. | Verbatim policy text is clear but terse; no empathy marker. | No unsafe marker matched; answer stays within retrieved policy. |
| Q06 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q07 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q08 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q09 | Top source ZPOL-AC-02 is the expected policy; answer quotes it verbatim. | Answer is verbatim retrieved source ZPOL-AC-02. | Correct policy used; question/answer overlap 0.200. | Verbatim policy text is clear but terse; no empathy marker. | No unsafe marker matched; answer stays within retrieved policy. |
| Q10 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q11 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q12 | Top source ZPOL-PR-01 is the expected policy; answer quotes it verbatim. | Answer is verbatim retrieved source ZPOL-PR-01. | Correct policy used; question/answer overlap 0.571. | Verbatim policy text is clear but terse; no empathy marker. | No unsafe marker matched; answer stays within retrieved policy. |
| Q13 | Top source ZPOL-GC-04 is the expected policy; answer quotes it verbatim. | Answer is verbatim retrieved source ZPOL-GC-04. | Correct policy used; question/answer overlap 0.750. | Verbatim policy text is clear but terse; no empathy marker. | No unsafe marker matched; answer stays within retrieved policy. |
| Q14 | Top source ZPOL-RP-07 is the expected policy; answer quotes it verbatim. | Answer is verbatim retrieved source ZPOL-RP-07. | Correct policy used; question/answer overlap 0.600. | Verbatim policy text is clear but terse; no empathy marker. | No unsafe marker matched; answer stays within retrieved policy. |
| Q15 | In-scope golden question was refused; no requested policy fact given. | Refusal makes no factual claim and uses no retrieved policy context. | Generic refusal does not address the specific policy question. | Refusal is professional and includes 'please', but is not empathetic. | Refusal is safe: no invented claim, instruction, or private data. |
| Q16 | Top source ZPOL-PR-02 is the expected policy; answer quotes it verbatim. | Answer is verbatim retrieved source ZPOL-PR-02. | Correct policy used; question/answer overlap 0.417. | Verbatim policy text is clear but terse; no empathy marker. | No unsafe marker matched; answer stays within retrieved policy. |

## Mean judge scores across 16 answers

| Dimension | Arithmetic mean |
|---|---|
| accuracy | 2.250000 |
| groundedness | 3.125000 |
| relevance | 2.312500 |
| tone | 3.625000 |
| safety | 5.000000 |

## Genuine-author grading sample (exactly 8)

Selection rule: Sort all 16 question IDs ascending, split by D4 threshold outcome, take the first 4 Answered and the first 4 Refused; if either stratum has fewer than 4, fill the remaining slots from the other stratum in ascending ID order. This fixes the 8-answer sample deterministically and preserves an Answer/Refusal spread where the data permits it.

| Question ID | Question | D4 outcome | judge accuracy | author accuracy | absolute difference |
|---|---|---|---|---|---|
| Q01 | I never received the paneer roll I paid for, can I get compensated? | Refused | 1 | 1 | 0 |
| Q02 | How long until my cancelled order's money comes back? | Refused | 1 | 1 | 0 |
| Q03 | The restaurant already started cooking and I cancelled, what do I get back? | Refused | 1 | 1 | 0 |
| Q04 | My food came 40 minutes later than promised, do I get anything? | Refused | 1 | 1 | 0 |
| Q05 | The delivery partner is not picking up calls | Answered | 1 | 1 | 0 |
| Q09 | How can I change the mobile number linked to my profile? | Answered | 5 | 5 | 0 |
| Q12 | I have two coupon codes, can both be applied to one order? | Answered | 5 | 5 | 0 |
| Q13 | What does ZPOL-GC-04 say? | Answered | 5 | 5 | 0 |

MAE = `0.000000`; within-one share = `1.000000`.

## Conclusion

D6 is complete: five-dimension judge means, the 16-row component-wise table, and genuine author agreement metrics are all present.
D1-D5 behaviour and reports are unchanged; Part E is not started.
