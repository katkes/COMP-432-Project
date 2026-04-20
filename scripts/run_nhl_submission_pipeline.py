"""Run the full NHL momentum submission pipeline and export CSV artifacts.

This is the main command-line entry point used by the final Colab notebook.
It loads the Kaggle and MoneyPuck data, builds leakage-safe team histories,
trains the course models, and writes the reported tables to CSV files.

Example:
    python scripts/run_nhl_submission_pipeline.py \
        --kaggle-csv kaggle_data.csv \
        --moneypuck-csv moneypuck_all_teams.csv \
        --output-dir artifacts/submission_outputs

Typical outputs:
    - merge_report.csv
    - split_summary.csv
    - all_results.csv
    - test_results.csv
    - gap_table.csv
    - optimization_sweep.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from nhl_data_pipeline import (  # noqa: E402
    build_split_tables,
    get_feature_sets,
    prepare_submission_tables,
    set_global_seed,
)
from nhl_model_pipeline import (  # noqa: E402
    build_best_test_predictions,
    run_submission_experiment,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the export pipeline."""

    parser = argparse.ArgumentParser(
        description="Run the COMP 432 NHL momentum pipeline.")
    parser.add_argument(
        "--kaggle-csv",
        default="kaggle_data.csv",
        help="Path to kaggle_data.csv")
    parser.add_argument(
        "--moneypuck-csv",
        default="moneypuck_all_teams.csv",
        help="Path to moneypuck_all_teams.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/submission_outputs",
        help="Directory where CSV outputs will be written",
    )
    return parser.parse_args()


def main() -> None:
    """Run the submission pipeline and persist the reported CSV tables."""

    args = parse_args()
    set_global_seed()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_sets = get_feature_sets()
    all_model_features = sorted(
        {column for columns in feature_sets.values() for column in columns})

    tables = prepare_submission_tables(args.kaggle_csv, args.moneypuck_csv)
    splits = build_split_tables(tables.model_df, all_model_features)
    experiment = run_submission_experiment(splits, feature_sets)
    best_model_report, best_test_predictions = build_best_test_predictions(
        experiment.test_results,
        experiment.artifacts,
    )

    csv_payloads = {
        "merge_report.csv": tables.merge_report,
        "unmatched_games.csv": tables.unmatched_games,
        "score_mismatches.csv": tables.score_mismatches,
        "integrity_report.csv": tables.integrity_report,
        "history_report.csv": tables.history_report,
        "split_summary.csv": splits.split_summary,
        "class_balance_summary.csv": splits.class_balance_summary,
        "missing_feature_report.csv": splits.missing_feature_report,
        "tuning_results.csv": experiment.tuning_results,
        "selected_model_report.csv": experiment.selected_model_report,
        "all_results.csv": experiment.all_results,
        "train_results.csv": experiment.train_results,
        "validation_results.csv": experiment.validation_results,
        "test_results.csv": experiment.test_results,
        "gap_table.csv": experiment.gap_table,
        "convergence_report.csv": experiment.convergence_report,
        "optimization_sweep.csv": experiment.optimization_df,
        "best_test_model_report.csv": best_model_report,
        "best_test_predictions.csv": best_test_predictions,
    }

    for filename, df in csv_payloads.items():
        df.to_csv(output_dir / filename, index=False)

    print(f"Wrote outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
