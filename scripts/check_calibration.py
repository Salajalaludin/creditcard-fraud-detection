"""Periksa apakah score model aktif dapat dibaca sebagai probabilitas fraud."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from fraud_detection.config import DEFAULT_DATA_PATH, MODELS_DIR, REPORTS_DIR  # noqa: E402
from fraud_detection.data import clean_transactions, load_transactions, stratified_train_validation_test_split  # noqa: E402
from fraud_detection.evaluation import bootstrap_intervals, classification_metrics  # noqa: E402
from tune_advanced_models import optimal_f1_threshold  # noqa: E402

SCORE_BANDS = (0.0, 0.05, 0.20, 0.40, 0.70, 1.0)


def logit(score: np.ndarray) -> np.ndarray:
    """Ubah score menjadi log-odds; clipping menghindari nilai tak hingga."""
    clipped = np.clip(score, 1e-3, 1 - 1e-3)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def summarize(y_true: np.ndarray, score: np.ndarray) -> dict:
    """Bandingkan jumlah fraud yang diperkirakan score dengan jumlah sebenarnya."""
    bands = []
    for lower, upper in zip(SCORE_BANDS[:-1], SCORE_BANDS[1:]):
        mask = (score >= lower) & ((score < upper) | (upper == 1.0))
        if mask.any():
            bands.append({
                "score_from": lower, "score_to": upper, "transactions": int(mask.sum()),
                "mean_score": float(score[mask].mean()), "fraud_rate": float(y_true[mask].mean()),
            })
    return {
        "brier": float(brier_score_loss(y_true, score)),
        "expected_fraud": float(score.sum()),
        "actual_fraud": int(y_true.sum()),
        "bands": bands,
    }


def main() -> None:
    """Fit Platt scaling pada validation, lalu bandingkan sebelum dan sesudah pada test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    frame, _ = clean_transactions(load_transactions(args.data))
    _, x_validation, x_test, _, y_validation, y_test = stratified_train_validation_test_split(frame)
    model = joblib.load(MODELS_DIR / "fraud_detection_model.joblib")
    raw_validation = model.predict_proba(x_validation)[:, 1]
    raw_test = model.predict_proba(x_test)[:, 1]

    scaler = LogisticRegression(C=1e6).fit(logit(raw_validation), y_validation)
    calibrated_validation = scaler.predict_proba(logit(raw_validation))[:, 1]
    calibrated_test = scaler.predict_proba(logit(raw_test))[:, 1]
    threshold, _ = optimal_f1_threshold(y_validation.to_numpy(), calibrated_validation)
    payload = {
        "method": "platt_scaling_fit_on_validation",
        "raw": summarize(y_test.to_numpy(), raw_test),
        "calibrated": summarize(y_test.to_numpy(), calibrated_test),
        "test_metrics": classification_metrics(y_test.to_numpy(), calibrated_test, threshold),
        "test_intervals_95": bootstrap_intervals(y_test.to_numpy(), calibrated_test, threshold),
        "note": "Check only; the calibrated score is not promoted to the active model.",
    }
    (REPORTS_DIR / "calibration_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
