# Part D D4: Grounded Answers and Similarity-Threshold Guardrail

## Objective

Build a grounded policy answer flow that retrieves context with the best-performing D3 retriever (Hybrid RRF k=60), answers using retrieved policy context only, and refuses out-of-scope/low-similarity questions using a dense cosine similarity threshold from the persisted D2 Chroma collection.

## Prompt design

- Role: policy assistant for Zomato Order Intelligence Platform.
- Required instruction (exact): `Answer only using the context below. If the answer is not in the context, say you do not know`
- Template placeholders: `{context}` and `{question}`; context is formatted as `[doc_id] <indexed policy text>`.

## Best-performing D3 retriever

- Retriever: `hybrid_rrf_k60`
- Justification: Hybrid RRF (k=60) had the highest measured MRR in D3 (0.653646) and tied for best Hit@3 (0.8125); it combines dense TF-IDF cosine and BM25 rankings. Cross-encoder (d) was identical to (c) due to unavailable local cross-encoder.

## Answer generation backend

- Backend: `deterministic_stub_top_policy_verbatim`
- Disclosure: No local generative LLM/model is available in this environment and no external API/key is used. Per project dependency-table stub behaviour, the answer is the top retrieved policy text returned verbatim. This is a deterministic stub, not an LLM.

## Out-of-scope questions (8)

| ID | Kind | Question |
|---|---|---|
| OOS-01 | near_domain | Do you deliver food orders to London or other cities outside India? |
| OOS-02 | near_domain | Can I schedule a biryani delivery for tomorrow morning at 9 AM? |
| OOS-03 | near_domain | How do I subscribe to a monthly Zomato Pro Plus membership plan? |
| OOS-04 | near_domain | Can I split one food order payment between UPI and cash on delivery? |
| OOS-05 | far_domain | What is the capital of France? |
| OOS-06 | far_domain | Who won the FIFA World Cup in 2022? |
| OOS-07 | far_domain | Explain how photosynthesis works in plants. |
| OOS-08 | far_domain | What is the square root of 144? |

## Similarity-threshold guardrail

- Similarity source: top dense cosine similarity from the persisted D2 Chroma collection (`chroma_store`, cosine space).
- Calculation: Chroma returns cosine distance; similarity is computed as `1 - distance` (D2 `distance_to_similarity`).
- RRF/BM25 scores are not used as the guardrail similarity.
- Refusal rule: if top dense cosine similarity < threshold, return exactly `I don't have information about that. Please contact support.` and do not generate an answer.
- If similarity >= threshold, retrieve context with Hybrid RRF and generate a grounded answer (deterministic stub = top retrieved policy text verbatim).

## Threshold sweep (6 rows)

| Threshold | Golden answered / 16 | Golden answered share | OOS refused / 8 | OOS refusal share | Combined correct / 24 | Combined correct-behaviour rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 6/16 | 0.3750 | 7/8 | 0.8750 | 13/24 | 0.5417 |
| 0.30 | 4/16 | 0.2500 | 8/8 | 1.0000 | 12/24 | 0.5000 |
| 0.35 | 2/16 | 0.1250 | 8/8 | 1.0000 | 10/24 | 0.4167 |
| 0.40 | 1/16 | 0.0625 | 8/8 | 1.0000 | 9/24 | 0.3750 |
| 0.45 | 1/16 | 0.0625 | 8/8 | 1.0000 | 9/24 | 0.3750 |
| 0.50 | 0/16 | 0.0000 | 8/8 | 1.0000 | 8/24 | 0.3333 |

## Selected threshold

- Selected threshold: **0.25** (highest combined correct-behaviour rate; tie-break would choose the lower threshold).
- Combined rate: **0.5417** (13/24); golden answered share 0.3750; OOS refusal share 0.8750.
- Why too high is harmful: a high threshold refuses valid in-scope golden questions (lower golden answered share), preventing users from receiving policy-grounded answers.
- Why too low is harmful: a low threshold allows unsupported/out-of-scope questions through (lower OOS refusal share), risking ungrounded or misleading answers.

## Examples

### Grounded answer example (golden)

- Question: I never received the paneer roll I paid for, can I get compensated?
- Top dense similarity: 0.160643 (threshold 0.25)
- Refused: True
- Retrieved source IDs: []
- Answer: I don't have information about that. Please contact support.

### Refusal example (out-of-scope)

- Question: Do you deliver food orders to London or other cities outside India?
- Top dense similarity: 0.100940 (threshold 0.25)
- Refused: True
- Answer: I don't have information about that. Please contact support.

## Limitations

- Generation is a deterministic stub (top retrieved policy text verbatim), not an LLM; it does not compose multi-policy answers or paraphrase.
- Retrieval uses lexical D3 methods (TF-IDF cosine + BM25) over 18 short policies; semantic paraphrases can still score low/high unpredictably.
- Threshold is tuned on only 16 golden + 8 OOS questions (small sample); it is not a production-calibrated safety boundary.
- Guardrail uses dense cosine similarity only, as specified; it does not verify answer factuality beyond retrieval grounding.
- D5/D6 (input/output guardrails beyond threshold, full evaluation) are not implemented.
