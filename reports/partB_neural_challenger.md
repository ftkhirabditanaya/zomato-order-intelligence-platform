# Part B Stage 3 — PyTorch Neural-Network Challenger

## Objective and protocol

Build `CancelMLP`, a binary cancellation-risk challenger to verified Stage 2 `logistic_default`, on the same original Part A `data/train.csv` / `data/test.csv`. Reuse **the same fitted `build_features` + `ColumnTransformer` preprocessing saved in `models/cancel_pipeline.joblib`**, transform `X` / `X_test`, convert sparse output to dense float32, and require finite arrays. Both have **32 features**; classes are `[0,1]`. Keep `freq_counts`, imputation, scaling, one-hot categories, feature order, test rows unchanged. Seed random / NumPy / PyTorch with **42**; deterministic PyTorch algorithms (warn-only).

**No test-set hyperparameter tuning, feature selection, model selection, threshold choice, early stopping, recalibration, or test-driven rescue.** Architecture, optimizer, scheduler, early-stopping rule, positive weighting, and Stage 2 threshold are fixed before test. Test is used only for final task-21 reporting. Threshold comes only from `models/cancel_threshold.json`, currently **0.13**, selected on Stage 2 **training out-of-fold** predictions by minimum INR-per-1,000 cost; not test. Script `scripts/partB_neural.py`. Report generated from actual verified run.

## Model (task 17)

Subclass `nn.Module`. Let `d=X_train.shape[1]=32`. Architecture:

```text
input d
 → Linear(d, 64) → BatchNorm1d(64) → ReLU
 → Linear(64, 32) → BatchNorm1d(32) → ReLU
 → Linear(32, 1) raw logit
```

Batch normalization precedes ReLU on **both hidden layers**; no output batch normalization or output ReLU. No sigmoid in `forward`; sigmoid is applied only outside for probabilities. All `nn.Linear` layers (`fc1`, `fc2`, `out`) use **He / Kaiming normal initialization** `nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")`; biases are zero. Batch-normalization `weight=1`, `bias=0`. No dropout.

### Parameter count, both ways

Printed `parameter_count_formula` and `sum_p_numel`; assertion `formula == actual`.

**4,417 = 4,417** for `d=32`.

1. Linear layers: `32×64 + 64 = 2,112`; `64×32 + 32 = 2,080`; `32×1 + 1 = 33`. Linear total **4,225**.
2. Batch normalization scale + shift: `64 + 64 + 32 + 32 = 192`.
3. Total `4,225 + 192 = 4,417`. `actual_parameter_count = sum(p.numel() for p in model.parameters()) = 4,417`. Non-trainable BatchNorm running mean / variance and `num_batches_tracked` are buffers, not counted.

## Binary loss + imbalance + optimizer (task 18)

Use **`nn.BCEWithLogitsLoss`** on raw output logits with float `[0,1]` targets shaped `[batch,1]`; this combines sigmoid + BCE stably. Separate BCE-with-sigmoid + `nn.BCELoss` would also satisfy PDF, but is not what this script uses. **Positive-class weighting counters imbalance:** `pos_weight = n_negative / n_positive = 8,942 / 626 = 14.27744510978044` in `BCEWithLogitsLoss(pos_weight=...)`, computed **only on `X_train` after stratified split**, not test. Stage2's XGBoost `scale_pos_weight` is separate. Actual full training class counts are `n_negative=8,942`, `n_positive=626`; validation class counts derive only from training validation split.

Optimizer **`torch.optim.Adam(model.parameters(), lr=0.001)`**, no other regularization. No SMOTE for Stage3. `pos_weight` affects loss, not threshold; threshold remains Stage2 `.13`.

## DataLoader + validation + five-step training loop (tasks 19–20)

**Split:** `train_test_split(X_dense, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)` on original `data/train.csv`, **not test**. Full train 9,568; `X_train=7,654`, `X_val=1,914`, `X_train + X_val`; validation is 20% of training; validation positive rate remains stratified. Feature transforms were already fitted on Stage2 original full training; Stage3 itself fits no test transforms. Validation evaluation receives NumPy `X_val`; no validation tensors are required. Test features are separate `X_test_dense` used only in task 21.

**Training `TensorDataset(X_train, y_train)`.** `X_train` float32; `y_train` float32 `[n_train,1]`. **`DataLoader(..., batch_size=256, shuffle=True, generator seeded 42)`.** Every batch follows, in order:

1. `optimizer.zero_grad()`
2. `logits = model(xb)` forward
3. `loss = criterion(logits, yb)` weighted BCE logits
4. `loss.backward()`
5. `optimizer.step()`

**Validation/evaluation uses `model.eval()` and `with torch.no_grad():`, no gradient tracking**; returns to `model.train()` next epoch. BatchNorm training mode on train; eval uses running statistics. Validation score `val_pr_auc = average_precision_score(y_val, val_proba)` where `val_proba = sigmoid(logits)`. Loss printed is **mean mini-batch training loss**, not validation loss.

### Scheduler + early stopping

`ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)`; each epoch `scheduler.step(val_pr_auc)`. Learning rate printed from `optimizer.param_groups[0]["lr"]`. Early stop monitors validation PR-AUC only, **not test**, `patience=8`, `max_epochs=60`. Track `best_score`, clone `best_state`, `best_epoch`, `epochs_since_improvement`, `stopped_epoch`. Save best, not last. Requirement example `torch.save(model.state_dict(), "models/cancel_mlp.pt")`; actual absolute repository-root `models/cancel_mlp.pt`. Training loss printed each epoch. Scheduler chosen because validation PR-AUC plateaued; epoch table shows effect.

### Actual epoch table

| epoch | loss | val_pr_auc | lr |
|---:|---:|---:|---:|
| 1 | 1.456308 | 0.183987 | 0.001000 |
| 2 | 1.176560 | 0.233076 | 0.001000 |
| 3 | 1.103068 | 0.247580 | 0.001000 |
| 4 | 1.065864 | 0.258296 | 0.001000 |
| 5 | 1.036594 | 0.261691 | 0.001000 |
| 6 | 1.017804 | 0.266880 | 0.001000 |
| 7 | 0.994707 | 0.268908 | 0.001000 |
| 8 | 0.977944 | 0.267083 | 0.001000 |
| 9 | 0.962477 | 0.265571 | 0.001000 |
| 10 | 0.948901 | 0.270736 | 0.001000 |
| 11 | 0.942323 | 0.269000 | 0.001000 |
| 12 | 0.931644 | 0.270070 | 0.001000 |
| 13 | 0.911017 | 0.269606 | 0.001000 |
| 14 | 0.902830 | 0.269652 | 0.001000 |
| 15 | 0.884183 | 0.270715 | 0.000500 |
| 16 | 0.883178 | 0.267552 | 0.000500 |
| 17 | 0.876263 | 0.266978 | 0.000500 |
| 18 | 0.867336 | 0.265664 | 0.000500 |

**Early stopping triggered epoch 18** (`stopped_epoch=18`, `epoch_count=18`, `stopped_epoch < 60`). **Best epoch 10**, `best_val_pr_auc=0.27073605361847924`. Scheduler reduced LR **0.001 → 0.0005**, visible at epoch 15 after patience-3 check; best remained epoch 10. Last eight epochs 11–18 supplied patience-8 stop. `patience=8`, `max_epochs=60`, scheduler printed. Not stopped at epoch 18 because LR fell, but because no validation PR-AUC improvement for eight epochs.

### Checkpoint reload

Load best `state_dict`, `model.eval()`, `torch.save`. Construct **fresh `CancelMLP(d)`**, `load_state_dict(torch.load("models/cancel_mlp.pt", map_location="cpu", weights_only=True))`, `eval()`. On `X_val`, **maximum absolute raw-logit difference = 0.0**, `reload_max_diff <= 1e-6`, `torch.testing.assert_allclose(..., atol=1e-6)`, validation count **1,914**. No test used checkpoint selection. **Artifact size 24,117 bytes < 25 MB.** Checkpoint SHA-256 recorded at final audit; value must correspond to current saved bytes.

## Final test comparison (task 21)

Same test `n=2,392`, **same Stage2 `.13` threshold rule**, sigmoid probabilities, prediction `p=1 iff p >= threshold`. Cost `FN=120`, `FP=15`; `(120*FN + 15*FP) / n * 1000` **INR per 1,000 orders**. FN missed cancellation; FP unnecessary confirmation. Confusion `[[TN,FP],[FN,TP]]`. PR-AUC threshold-independent; recall `TP/(TP+FN)`; precision `TP/(TP+FP)`; accuracy `(TN+TP)/n`. Stage2 metrics computed from saved pipeline `predict_proba`, not reused invented numbers.

| model | PR-AUC | recall | precision | accuracy | cost per 1,000 | threshold | confusion `[[TN,FP],[FN,TP]]` |
|---|---:|---:|---:|---:|---:|---:|---|
| Stage2 `logistic_default` | 0.338819 | 0.509554 | 0.258065 | 0.871656 | 5305.183946 | .13 | `[[2005,230],[77,80]]` |
| `CancelMLP` | 0.301320 | 0.974522 | 0.074927 | 0.208612 | 12046.404682 | .13 | `[[346,1889],[4,153]]` |

At `.13`, Stage2 flags `230+80=310`; CancelMLP flags `1,889+153=2,042`. CancelMLP recall is higher (**.975** vs **.510**) but precision collapses (**.075** vs **.258**), PR-AUC is lower (**.301** vs **.339**), accuracy is lower (**.209** vs **.872**), and cost is higher (**12,046** vs **5,305** per 1,000). CancelMLP has fewer FN (4 vs77) but vastly more FP (1,889 vs230); FN is costlier (`120`) than FP (`15`), but FP volume dominates. No calibration or accuracy-threshold tradeoff at `.5` for MLP because `.5` was not test-tuned; `.5` Stage2 comparison remains in Stage2 report.

### Recommendation — 55 words (limit 150)

**Serve Stage2 logistic regression at its fixed threshold, choosing interpretability and lower expected operating cost.** On identical test data, PR-AUC **0.339 vs 0.301**; recall **0.510 vs 0.975**; precision **0.258 vs 0.075**; accuracy **0.872 vs 0.209**; INR per 1,000 cost **5305 vs 12046**. Logistic regression is inspectable; CancelMLP is opaque, so any saving must justify inspection burden and robustness checks. Actual generated recommendation word count printed by script; verify **≤150**. Condition says not causation.

## Verification + limitations + conclusion

- Focused + full pytest; `python -m compileall src scripts tests`; `git diff --check`; artifact existence/size/SHA256/reload; no prohibited files; no test leakage.
- Focused checks `tests/test_partB_completion.py`: 4,417 formula=actual; order + output; Kaiming source; BCE logits + positive weight + Adam; five-step order; no-grad; batch256; stratified validation; scheduler + patience + max60; best checkpoint reload; size; metric formulas; confusion; output `1e-6`.
- **Warnings:** CRLF notices not content; no hidden failed checks; `shap`/`imblearn` irrelevant Stage3; no Part C/D/E. No accuracy-only recommendation. No causal interpretation. Synthetic data; order-time `prep_time_min`/`rider_load` availability assumed per Part B; unknown categories ignored; class imbalance + `pos_weight` not calibration; no robustness/drift/fairness test in Part B. **Conclusion:** architecture, training, scheduler, early stopping, checkpoint, final test comparison verified; **retain verified Stage2 logistic as served candidate, CancelMLP challenger not chosen.**
