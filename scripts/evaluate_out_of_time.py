"""Evaluasi out-of-time: model belajar dari transaksi awal dan dinilai pada transaksi berikutnya."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.base import clone

from fraud_detection.config import DEFAULT_DATA_PATH, FEATURE_COLUMNS, REPORTS_DIR, TARGET, ensure_output_directories  # noqa: E402
from fraud_detection.data import chronological_train_validation_test_split, clean_transactions, load_transactions  # noqa: E402
from fraud_detection.evaluation import bootstrap_intervals, classification_metrics, ranking_metrics_at_k  # noqa: E402
from train_baseline import candidates  # noqa: E402
from tune_advanced_models import build_tuning_candidates, optimal_f1_threshold  # noqa: E402

# Empat periode uji enam jam pada hari kedua. Setiap periode hanya boleh memakai
# transaksi sebelum periode itu untuk training dan pemilihan threshold.
ROLLING_HOURS = ((24, 30), (30, 36), (36, 42), (42, 48))
VALIDATION_SHARE = 0.18


def parse_args() -> argparse.Namespace:
    """Baca lokasi dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    return parser.parse_args()


def fixed_split(frame: pd.DataFrame, model: object) -> dict:
    """Nilai model aktif pada split kronologis 70/15/15."""
    x_train, x_validation, x_test, y_train, y_validation, y_test = chronological_train_validation_test_split(frame)
    model = clone(model).fit(x_train, y_train)
    validation_score = model.predict_proba(x_validation)[:, 1]
    threshold, _ = optimal_f1_threshold(y_validation.to_numpy(), validation_score)
    test_score = model.predict_proba(x_test)[:, 1]
    caught = (test_score >= threshold) & (y_test.to_numpy() == 1)
    return {
        "threshold": threshold,
        "class_counts": {
            "train_fraud": int(y_train.sum()),
            "validation_fraud": int(y_validation.sum()),
            "test_fraud": int(y_test.sum()),
        },
        "validation": classification_metrics(y_validation.to_numpy(), validation_score, threshold),
        "test": {
            **classification_metrics(y_test.to_numpy(), test_score, threshold),
            **ranking_metrics_at_k(y_test.to_numpy(), test_score),
            "detected_fraud_amount": float(x_test.loc[caught, "Amount"].sum()),
            "total_fraud_amount": float(x_test.loc[y_test == 1, "Amount"].sum()),
        },
        "test_intervals_95": bootstrap_intervals(y_test.to_numpy(), test_score, threshold),
    }


def rolling_evaluation(frame: pd.DataFrame, models: dict[str, object]) -> tuple[list[dict], list[dict]]:
    """Latih ulang setiap model untuk tiap periode uji, lalu gabungkan hasilnya."""
    ordered = frame.sort_values("Time", kind="stable")
    hour = ordered["Time"] / 3600
    rows: list[dict] = []
    for start, end in ROLLING_HOURS:
        past = ordered.loc[hour < start]
        # Batas akhir dibuat terbuka pada periode terakhir agar tidak ada baris terbuang.
        current = ordered.loc[(hour >= start) & ((hour < end) | (end == ROLLING_HOURS[-1][1]))]
        cut = int(len(past) * (1 - VALIDATION_SHARE))
        train, validation = past.iloc[:cut], past.iloc[cut:]
        for name, model in models.items():
            fitted = clone(model).fit(train[FEATURE_COLUMNS], train[TARGET])
            threshold, _ = optimal_f1_threshold(
                validation[TARGET].to_numpy(), fitted.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
            )
            score = fitted.predict_proba(current[FEATURE_COLUMNS])[:, 1]
            rows.append({"period": f"{start}-{end}h", "model": name, **classification_metrics(current[TARGET].to_numpy(), score, threshold)})
            print(f"{start}-{end}h {name}: F1={rows[-1]['f1']:.3f}", flush=True)

    # Jumlah TP/FP/FN digabung karena fraud per periode terlalu sedikit untuk dirata-rata.
    summary = []
    for name, group in pd.DataFrame(rows).groupby("model", sort=False):
        tp, fp, fn = (int(group[key].sum()) for key in ("true_positive", "false_positive", "false_negative"))
        summary.append(
            {
                "model": name,
                "test_fraud": tp + fn,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn),
                "f1": 2 * tp / (2 * tp + fp + fn),
                "f1_lowest_period": float(group["f1"].min()),
                "f1_highest_period": float(group["f1"].max()),
                "mean_pr_auc": float(group["pr_auc"].mean()),
            }
        )
    return rows, summary


def main() -> None:
    """Jalankan kedua protokol dan simpan satu laporan."""
    args = parse_args()
    ensure_output_directories()
    frame, _ = clean_transactions(load_transactions(args.data))
    tuned = build_tuning_candidates()
    models = {
        "logistic_regression": candidates()["logistic_regression"],
        "extra_trees_leaf1": tuned["extra_trees_leaf1"],
        "xgb_d4_w3": tuned["xgb_d4_w3"],
    }
    rows, summary = rolling_evaluation(frame, models)
    payload = {
        "protocol": "pseudo_out_of_time_70_15_15",
        "model": "extra_trees_leaf1_frozen_parameters",
        "threshold_selected_on": "chronological_validation",
        **fixed_split(frame, tuned["extra_trees_leaf1"]),
        "rolling_summary": summary,
        "rolling_periods": rows,
        "caveat": "Hyperparameters were informed by earlier random-split experiments; external future data is still required.",
    }
    (REPORTS_DIR / "out_of_time_evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(json.dumps({key: payload[key] for key in ("threshold", "class_counts", "test", "test_intervals_95")}, indent=2))


if __name__ == "__main__":
    main()
