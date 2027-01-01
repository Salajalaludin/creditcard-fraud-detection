"""Bandingkan distribusi transaksi awal dan transaksi terbaru menggunakan PSI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fraud_detection.config import DEFAULT_DATA_PATH, FEATURE_COLUMNS, REPORTS_DIR, ensure_output_directories  # noqa: E402
from fraud_detection.data import chronological_train_validation_test_split, clean_transactions, load_transactions  # noqa: E402
from fraud_detection.monitoring import drift_level, population_stability_index  # noqa: E402

SECONDS_PER_DAY = 86_400


def main() -> None:
    """Hitung PSI setiap fitur terhadap dua acuan dan simpan untuk dashboard.

    Acuan pertama adalah periode training. Acuan kedua adalah jam yang sama pada
    hari sebelumnya, untuk memisahkan pola harian dari perubahan yang sebenarnya.
    Time tidak diikutkan karena nilainya memang selalu bertambah.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    ensure_output_directories()
    frame, _ = clean_transactions(load_transactions(args.data))
    reference, _, current, *_ = chronological_train_validation_test_split(frame)
    same_hours = frame.loc[
        frame["Time"].between(current["Time"].min() - SECONDS_PER_DAY, current["Time"].max() - SECONDS_PER_DAY)
    ]

    rows = []
    for feature in FEATURE_COLUMNS:
        if feature == "Time":
            continue
        psi = population_stability_index(reference[feature], current[feature])
        psi_same_hours = population_stability_index(same_hours[feature], current[feature])
        rows.append({
            "feature": feature,
            "psi": psi,
            "drift_level": drift_level(psi),
            "psi_same_hours": psi_same_hours,
            "drift_level_same_hours": drift_level(psi_same_hours),
        })
    report = pd.DataFrame(rows).sort_values("psi", ascending=False)
    report.to_csv(REPORTS_DIR / "drift_report.csv", index=False)
    summary = {
        "reference": "chronological_train_first_70_percent",
        "current": "chronological_test_last_15_percent",
        "features": len(report),
        "investigate": int((report["drift_level"] == "Investigate").sum()),
        "monitor": int((report["drift_level"] == "Monitor").sum()),
        "max_psi": float(report["psi"].max()),
        "same_hours_investigate": int((report["drift_level_same_hours"] == "Investigate").sum()),
        "same_hours_monitor": int((report["drift_level_same_hours"] == "Monitor").sum()),
        "note": "Replace current data with production batches for operational monitoring.",
    }
    (REPORTS_DIR / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(report.head(15).round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
