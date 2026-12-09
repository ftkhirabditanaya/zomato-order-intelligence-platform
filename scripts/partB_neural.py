"""Part B Stage3 PyTorch CancelMLP; PDF tasks17-21; no test-set selection; seed42."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
MODELS = PROJECT_ROOT / "models"
RANDOM_STATE = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 0.001
FALSE_NEGATIVE_COST = 120.0
FALSE_POSITIVE_COST = 15.0
COST_SCALE = 1000.0
CANCEL_TARGET = "cancelled"
MODEL_PATH = MODELS / "cancel_mlp.pt"
CANCEL_PIPELINE_PATH = MODELS / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODELS / "cancel_threshold.json"

torch.manual_seed(RANDOM_STATE)
torch.use_deterministic_algorithms(True, warn_only=True)


class CancelMLP(nn.Module):
    """input→64 BN→ReLU→32 BN→ReLU→1; output logit no BN/ReLU; He init."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x)  # raw logit, shape [batch,1]; no sigmoid/ReLU/BN


def parameter_count_formula(model: CancelMLP) -> int:
    """Linear in*out + bias + BN scale/shift; assert equality against actual params."""
    linear = [(m.in_features, m.out_features) for m in model.modules() if isinstance(m, nn.Linear)]
    linear_params = sum(in_features * out_features + out_features for in_features, out_features in linear)
    batchnorm_params = sum(
        (m.num_features + m.num_features) for m in model.modules() if isinstance(m, nn.BatchNorm1d)
    )
    return int(linear_params + batchnorm_params)


def actual_parameter_count(model: CancelMLP) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _proba_logits(model: nn.Module, X: np.ndarray, *, batch_size: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_chunks = []
    with torch.no_grad():  # evaluation without gradient tracking
        for start in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32)
            logits_chunks.append(model(xb).cpu().numpy().ravel())
    logits = np.concatenate(logits_chunks) if logits_chunks else np.array([], dtype=float)
    proba = 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))
    return proba, logits


def _predict_proba(model: nn.Module, X: np.ndarray) -> np.ndarray:
    return _proba_logits(model, X)[0]


def _cost(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> float:
    pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = _confusion(y_true, pred)
    return float((FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp) / len(y_true) * COST_SCALE)


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tn, fp, fn, tp


def _md(headers: list[str], rows: list[list[object]], digits: int = 6) -> str:
    def fmt(v: object) -> str:
        if isinstance(v, float):
            return f"{v:.{digits}f}"
        return str(v)

    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(fmt(v) for v in row) + " |" for row in rows)
    return "\n".join(out)


def _metric_set(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = _confusion(y_true, pred)
    return {
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "accuracy": float((tn + tp) / len(y_true)) if len(y_true) else 0.0,
        "cost_per_1000": _cost(y_true, y_proba, threshold),
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def main() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
    MODELS.mkdir(exist_ok=True)

    train = pd.read_csv(DATA / "train.csv").reset_index(drop=True)
    test = pd.read_csv(DATA / "test.csv").reset_index(drop=True)  # no test during train/val
    X_raw, y = split_xy(train, CANCEL_TARGET)
    X_test_raw, y_test = split_xy(test, CANCEL_TARGET)
    y = y.astype(int).reset_index(drop=True)
    y_test = y_test.astype(int).reset_index(drop=True)

    cancel_pipeline = joblib.load(CANCEL_PIPELINE_PATH)  # trusted local saved Stage2 artifact only
    # Stage2 fitted preprocessing. Feature transformer + ColumnTransformer already fitted full original train in Stage2.
    feature_transformer = cancel_pipeline.named_steps["features"]
    preprocessor = cancel_pipeline.named_steps["preprocessor"]
    X_engineered = feature_transformer.transform(X_raw)
    X_test_engineered = feature_transformer.transform(X_test_raw)
    X_dense = preprocessor.transform(X_engineered)
    X_dense = X_dense.toarray() if hasattr(X_dense, "toarray") else X_dense
    X_test_dense = preprocessor.transform(X_test_engineered)
    X_test_dense = X_test_dense.toarray() if hasattr(X_test_dense, "toarray") else X_test_dense
    X_dense = np.asarray(X_dense, dtype=np.float32)
    X_test_dense = np.asarray(X_test_dense, dtype=np.float32)
    assert np.isfinite(X_dense).all() and np.isfinite(X_test_dense).all()
    input_dim = X_dense.shape[1]
    feature_names = np.asarray(preprocessor.get_feature_names_out(), dtype=str)
    assert len(feature_names) == input_dim
    print("Stage3 input_dim", input_dim, "same Stage2 preprocessing; no test; seed42; CancelMLP")

    # Stratified20% of original training set as validation; no test. random_state42.
    X_train_np, X_val_np, y_train_np, y_val_np = train_test_split(X_dense, y.to_numpy(dtype=int), test_size=0.2, random_state=RANDOM_STATE, shuffle=True, stratify=y.to_numpy(dtype=int))
    X_train_t = torch.as_tensor(X_train_np, dtype=torch.float32)
    y_train_t = torch.as_tensor(y_train_np, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(RANDOM_STATE))
    model = CancelMLP(input_dim)
    formula_count = parameter_count_formula(model)
    actual_count = actual_parameter_count(model)
    assert formula_count == actual_count, (formula_count, actual_count)
    print("parameter_count_formula", formula_count, "sum_p_numel", actual_count, "equal", formula_count == actual_count)

    n_positive = int(y_train_np.sum())
    n_negative = int((y_train_np == 0).sum())
    pos_weight_value = n_negative / n_positive
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    print("BCEWithLogits positive_weight", pos_weight_value, "Adam lr", LEARNING_RATE, "batch", BATCH_SIZE, "scheduler ReduceLROnPlateau max patience3")

    best_score = -np.inf
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    epochs_since_improvement = 0
    epoch_rows = []
    stopped_epoch = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()  # 1 zero gradients
            logits = model(xb)  # 2 forward
            loss = criterion(logits, yb)  # 3 loss positive-weighted BCE logits
            loss.backward()  # 4 backward
            optimizer.step()  # 5 optimiser step
            total_loss += float(loss.detach().cpu().numpy())
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)
        val_proba, _ = _proba_logits(model, X_val_np)
        val_pr_auc = float(average_precision_score(y_val_np, val_proba))
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_pr_auc)
        epoch_rows.append({"epoch": epoch, "loss": train_loss, "val_pr_auc": val_pr_auc, "lr": current_lr})
        print(f"epoch {epoch:02d} loss={train_loss:.6f} val_pr_auc={val_pr_auc:.6f} lr={current_lr:.8f}")
        if val_pr_auc > best_score:
            best_score = val_pr_auc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
        if epochs_since_improvement >= PATIENCE:
            stopped_epoch = epoch
            print("EARLY STOPPING", "epoch", epoch, "best_epoch", best_epoch, "best_score", best_score, "patience", PATIENCE)
            break
    stopped_epoch = stopped_epoch or len(epoch_rows)
    model.load_state_dict(best_state)
    model.eval()
    torch.save(model.state_dict(), MODEL_PATH)
    size = MODEL_PATH.stat().st_size
    assert size < 25 * 1024 * 1024
    print("saved best weights", MODEL_PATH, "size", size, "best_epoch", best_epoch, "best_val_pr_auc", best_score, "stopped_epoch", stopped_epoch)

    # Reload best weights into freshly constructed model; verify logits match on validation.
    reloaded = CancelMLP(input_dim)
    reloaded.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    reloaded.eval()
    _, original_logits = _proba_logits(model, X_val_np)
    _, reloaded_logits = _proba_logits(reloaded, X_val_np)
    reload_max_diff = float(np.max(np.abs(original_logits - reloaded_logits))) if len(original_logits) else 0.0
    assert reload_max_diff <= 1e-6, reload_max_diff
    np.testing.assert_allclose(original_logits, reloaded_logits, atol=1e-6)
    print("checkpoint reload max logit diff", reload_max_diff, "validation count", len(original_logits))

    # Final test only after MLP hyperparameters + early stopping + Stage2 threshold fixed; no test selection.
    threshold_payload = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    chosen_threshold = float(threshold_payload["threshold"])
    assert chosen_threshold == float(json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"])
    y_test_arr = y_test.to_numpy(dtype=int)
    test_proba = _predict_proba(reloaded, X_test_dense)
    assert len(test_proba) == len(y_test_arr) and np.isfinite(test_proba).all() and ((test_proba >= 0) & (test_proba <= 1)).all()
    mlp_metrics = _metric_set(y_test_arr, test_proba, chosen_threshold)

    # Best verified Stage2 model at SAME threshold + same test + same rule; no test-derived threshold.
    stage2 = joblib.load(CANCEL_PIPELINE_PATH)  # trusted local; fitted Stage2 full train
    X_test_raw_for_stage2, _ = split_xy(test, CANCEL_TARGET)
    stage2_proba = stage2.predict_proba(X_test_raw_for_stage2)[:, 1]
    stage2_metrics = _metric_set(y_test_arr, stage2_proba, chosen_threshold)
    print("TEST COMPARISON best Stage2 vs CancelMLP at Stage2 chosen threshold", chosen_threshold)
    print("Stage2", stage2_metrics)
    print("CancelMLP", mlp_metrics)
    print("comparison table", _md(["model", "pr_auc", "recall", "precision", "cost_per_1000", "threshold"], [[name, m["pr_auc"], m["recall"], m["precision"], m["cost_per_1000"], m["threshold"]] for name, m in [("Stage2_" + str(threshold_payload["model"]), stage2_metrics), ("CancelMLP", mlp_metrics)]]))

    recommendation = _recommendation(stage2_metrics, mlp_metrics)
    print("RECOMMENDATION <=150 words", recommendation, "word_count", len(recommendation.split()))
    print("epoch_table_markdown")
    print(_md(["epoch", "loss", "val_pr_auc", "lr"], [[r["epoch"], r["loss"], r["val_pr_auc"], r["lr"]] for r in epoch_rows]))
    print("stage3_summary_json", json.dumps({"params_formula": formula_count, "params_actual": actual_count, "best_epoch": best_epoch, "stopped_epoch": stopped_epoch, "best_val_pr_auc": best_score, "reload_max_diff": reload_max_diff, "threshold": chosen_threshold, "stage2_metrics": stage2_metrics, "cancel_mlp_metrics": mlp_metrics, "model_size": size, "epoch_count": len(epoch_rows), "scheduler": "ReduceLROnPlateau", "early_stopping_triggered": stopped_epoch < MAX_EPOCHS, "recommendation": recommendation}, indent=2))


def _recommendation(stage2: dict[str, Any], mlp: dict[str, Any]) -> str:
    better_pr = mlp["pr_auc"] > stage2["pr_auc"]
    lower_cost = mlp["cost_per_1000"] < stage2["cost_per_1000"]
    if better_pr and lower_cost:
        choice = "Serve CancelMLP: it improves PR-AUC and lowers operating cost on identical test data"
    elif stage2["pr_auc"] >= mlp["pr_auc"] and stage2["cost_per_1000"] <= mlp["cost_per_1000"]:
        choice = "Serve Stage2 logistic regression at its fixed threshold, choosing interpretability and lower expected operating cost"
    else:
        choice = "Choose by explicit PR-AUC, accuracy, operating-cost trade-off; no operational dominance shown"
    comparison = (
        f" PR-AUC {stage2['pr_auc']:.3f} vs {mlp['pr_auc']:.3f}; recall {stage2['recall']:.3f} vs {mlp['recall']:.3f}; "
        f"precision {stage2['precision']:.3f} vs {mlp['precision']:.3f}; accuracy {stage2.get('accuracy', 0.0):.3f} vs {mlp.get('accuracy', 0.0):.3f}; "
        f"INR per 1,000 cost {stage2['cost_per_1000']:.0f} vs {mlp['cost_per_1000']:.0f}. "
        "Logistic regression is inspectable; CancelMLP is opaque, so any saving must justify inspection burden and robustness checks."
    )
    words = (choice + "." + comparison).split()
    return " ".join(words[:150])


if __name__ == "__main__":
    main()
