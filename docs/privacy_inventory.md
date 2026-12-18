# Part E Task 6(ii) ? Privacy Inventory

## Scope
This inventory covers **every column of every generated data file** (the 6 generated CSV files by column and the 2 generated JSON files by key), as produced by `data/generate_data.py`.

Classification definitions (project context):
- **Direct identifier:** directly identifies or can directly point to a specific individual or record.
- **Quasi-identifier:** may identify or single out someone when combined with other information.
- **Non-identifying:** does not directly identify a person and is not reasonably identifying by itself in this project context.

All data in this repository is synthetically generated (no real Zomato users/orders). Classifications still follow privacy discipline as if the schema could hold real data.

## 1) `data/restaurants.csv` (240 rows)

| File | Column/Key | Classification | Decision / treatment | Reason |
|---|---|---|---|---|
| restaurants.csv | restaurant_id | Quasi-identifier | Keep as internal synthetic key; do not treat as personal ID; avoid exposing in public logs. | Generated restaurant key; not a person identifier, but can link records across files. |
| restaurants.csv | cuisine | Non-identifying | Keep. | Restaurant category attribute. |
| restaurants.csv | rating | Non-identifying | Keep. | Aggregate restaurant rating. |
| restaurants.csv | avg_prep_min | Non-identifying | Keep. | Operational preparation metric. |
| restaurants.csv | price_tier | Non-identifying | Keep. | Coarse price category. |

## 2) `data/customers.csv` (1,800 rows)

| File | Column/Key | Classification | Decision / treatment | Reason |
|---|---|---|---|---|
| customers.csv | customer_id | Direct identifier (record-level) | Keep in source data only; do not log raw IDs in prediction logs; if analytics linkage is needed, pseudonymise/hash before external use. | Unique generated customer key; directly points to a specific customer record. |
| customers.csv | city | Quasi-identifier | Keep; treat as coarse location quasi-identifier in combination with other attributes. | City narrows population; low risk alone but can contribute to re-identification in combinations. |
| customers.csv | monthly_orders | Quasi-identifier | Keep; minimize in exports. | Behavioral profile attribute; can help single out individuals when combined. |
| customers.csv | avg_order_value_inr | Quasi-identifier | Keep; minimize in exports. | Spending behavior attribute; can contribute to profiling/linkage. |
| customers.csv | promo_share | Quasi-identifier | Keep; minimize in exports. | Behavioral ratio; potentially singling in combination. |
| customers.csv | late_night_share | Quasi-identifier | Keep; minimize in exports. | Behavioral/time-pattern attribute; can contribute to linkage. |

## 3) `data/orders.csv` (12,400 rows, generated dirty raw orders)

| File | Column/Key | Classification | Decision / treatment | Reason |
|---|---|---|---|---|
| orders.csv | order_id | Direct identifier (record-level) | Keep in source data only; do not log raw IDs in prediction logs. | Unique order record key. |
| orders.csv | customer_id | Direct identifier (record-level) | Keep in source data only; do not log; pseudonymise if cross-system analytics required. | Direct link to a customer record. |
| orders.csv | restaurant_id | Quasi-identifier | Keep as operational key; do not log raw IDs. | Links to restaurant record; not personal but linkable. |
| orders.csv | order_ts | Quasi-identifier | Keep for modeling/audit; avoid logging raw timestamps with IDs; coarsen for reporting. | Timestamp can contribute to re-identification when combined with location/IDs. |
| orders.csv | city | Quasi-identifier | Keep; coarse location. | Location quasi-identifier. |
| orders.csv | items | Non-identifying | Keep. | Order-size attribute. |
| orders.csv | order_value_inr | Quasi-identifier | Keep; avoid combining with IDs in logs. | Transaction value can contribute to linkage in rare combinations. |
| orders.csv | distance_km | Non-identifying | Keep. | Delivery distance measurement. |
| orders.csv | prep_time_min | Non-identifying | Keep. | Operational preparation estimate. |
| orders.csv | rider_load | Non-identifying | Keep. | Operational workload count. |
| orders.csv | weather | Non-identifying | Keep. | Contextual weather category. |
| orders.csv | payment_mode | Quasi-identifier | Keep; do not log with IDs. | Payment method can be sensitive in combination and is personal-finance related. |
| orders.csv | promo_used | Non-identifying | Keep. | Binary promo indicator. |
| orders.csv | delivery_time_min | Non-identifying | Keep. | Outcome/operational metric. |
| orders.csv | cancelled | Non-identifying | Keep. | Outcome label. |
| orders.csv | refund_issued | Non-identifying | Keep (leakage field excluded from model features). | Outcome/administrative flag; not personal identifier by itself. |

## 4) `data/anomaly_truth.csv` (120 rows)

| File | Column/Key | Classification | Decision / treatment | Reason |
|---|---|---|---|---|
| anomaly_truth.csv | order_id | Direct identifier (record-level) | Keep in source data only; do not log raw IDs. | Direct pointer to a specific order record. |

## 5) `data/interactions.csv` (19,694 rows)

| File | Column/Key | Classification | Decision / treatment | Reason |
|---|---|---|---|---|
| interactions.csv | user_id | Direct identifier (record-level) | Keep in source data only; do not log; pseudonymise for external analytics. | Unique generated user key for rating panel (explicitly not `customers.csv` customer_id). |
| interactions.csv | restaurant_id | Quasi-identifier | Keep as link key; avoid logging raw IDs. | Links to restaurant record. |
| interactions.csv | rating | Non-identifying | Keep. | User-provided rating value (1?5). |

## 6) `data/tickets.csv` (600 rows)

| File | Column/Key | Classification | Decision / treatment | Reason |
|---|---|---|---|---|
| tickets.csv | ticket_id | Direct identifier (record-level) | Keep in source data only; do not log raw IDs. | Unique support ticket record key. |
| tickets.csv | text | Quasi-identifier | Keep for support model training/evaluation; do not log raw ticket text in prediction logs; redact/minimize before sharing. | Free text can contain names/contact/order details in real systems; synthetic here but treated as potentially sensitive unstructured content. |
| tickets.csv | category | Non-identifying | Keep. | Ticket category label. |

## 7) `data/help_center.json` (18 records)

| File | Column/Key | Classification | Decision / treatment | Reason |
|---|---|---|---|---|
| help_center.json | doc_id | Quasi-identifier | Keep; safe internal policy-document key. | Internal document identifier; not personal. |
| help_center.json | text | Non-identifying | Keep; public/internal policy text. | Policy content, not personal data. |

## 8) `data/golden_set.json` (16 records)

| File | Column/Key | Classification | Decision / treatment | Reason |
|---|---|---|---|---|
| golden_set.json | question | Non-identifying | Keep; do not treat as user PII. | Curated evaluation question text (synthetic project test question). |
| golden_set.json | expected_doc_id | Quasi-identifier | Keep; internal doc key reference. | References policy doc_id. |

## Prediction-log decision (E4 logging context)

**Decision:** Prediction logs should **not store direct identifiers or raw request bodies at all**. If future debugging requires linkage, store a **pseudonymised** (hashed, keyed) request/order correlation token produced by a controlled service ? not raw `order_id`, `customer_id`, phone, email, address, or ticket text.

**Why (current E4 implementation):** Current E4 logs (`logs/predictions.jsonl`) store only timestamp, model_version, endpoint, safe prediction summary, confidence, and latency_ms. They do **not** store raw request bodies, support questions, retrieved policy text, or personal identifiers. This is the correct default for production-like telemetry.

**Definitions (one sentence each):**
- **Pseudonymisation:** replacing an identifier with a separate token (such as a keyed hash) so the data can be linked only with additional controlled information.
- **Anonymisation:** irreversibly transforming data so individuals can no longer be identified directly or indirectly by any party, taking account of all means reasonably likely to be used.

**Why pseudonymisation is not anonymisation:** Pseudonymised data remains personal/re-identifiable to anyone holding the key or linkage table, whereas anonymised data cannot be re-identified by reasonable means.

**Current log confirmation:** Existing E4 implementation and tests confirm prediction logs contain no request bodies and no personal identifiers (only safe metadata/prediction summaries).
