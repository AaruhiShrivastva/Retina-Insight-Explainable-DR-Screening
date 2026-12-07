"""Model comparison, SQLite benchmark synchronization, and final test evaluation runner."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

# Set KERAS_HOME before TensorFlow initializes
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_LOCAL_KERAS_CACHE = _PROJECT_ROOT / ".keras"
if _LOCAL_KERAS_CACHE.is_dir() and "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = str(_LOCAL_KERAS_CACHE)

from configs.training_config import config
from src.database.db_manager import DatabaseManager
from src.evaluation.evaluate import evaluate_model
from src.evaluation.visualizer import plot_model_comparison

LOGGER = logging.getLogger(__name__)


def collect_model_benchmarks(
    reports_dir: Path | str = config.REPORTS_DIR,
    split: str = "validation",
) -> pd.DataFrame:
    """Collect saved evaluation metrics and training durations across all supported architectures."""
    reports_path = Path(reports_dir).resolve()
    rows: list[dict[str, Any]] = []

    for arch in config.SUPPORTED_ARCHITECTURES:
        metrics_file = reports_path / f"{arch}_{split}_metrics.json"
        if not metrics_file.is_file():
            continue

        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        training_time = None
        epochs_completed = None
        history_file = reports_path / f"{arch}_history.json"
        if history_file.is_file():
            with open(history_file, "r", encoding="utf-8") as hf:
                hist_data = json.load(hf)
                training_time = hist_data.get("total_training_time_seconds")
                epochs_completed = (
                    int(hist_data.get("epochs_stage1_completed", 0))
                    + int(hist_data.get("epochs_stage2_completed", 0))
                )

        rows.append({
            "architecture": arch,
            "split": metrics.get("split", split),
            "num_samples": metrics.get("num_samples"),
            "accuracy": metrics.get("accuracy"),
            "quadratic_weighted_kappa": metrics.get("quadratic_weighted_kappa"),
            "macro_f1": metrics.get("macro_f1"),
            "weighted_f1": metrics.get("weighted_f1"),
            "macro_precision": metrics.get("macro_precision"),
            "macro_recall": metrics.get("macro_recall"),
            "roc_auc_macro": metrics.get("roc_auc_macro"),
            "epochs_completed": epochs_completed,
            "training_time_seconds": training_time,
            "inference_latency_ms_per_sample": metrics.get("inference_latency_ms_per_sample"),
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.sort_values(
        by=["quadratic_weighted_kappa", "macro_f1", "accuracy"],
        ascending=False,
    ).reset_index(drop=True)


def generate_comparison_report(
    comparison_df: pd.DataFrame,
    missing_architectures: list[str],
    output_md_path: Path | str,
    test_metrics: dict[str, Any] | None = None,
) -> Path:
    """Write an objective Markdown comparison report from measured validation/test metrics."""
    out_path = Path(output_md_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# RetinaInsight Model Comparison Report",
        "",
        "This report summarizes measured validation performance across transfer learning architectures evaluated on the stratified APTOS 2019 validation split ($N = 540$).",
        "",
    ]

    if comparison_df.empty:
        lines.append("No trained model validation metrics were found under `outputs/reports/`.")
    else:
        lines.extend([
            "## Validation Benchmark Summary",
            "",
            comparison_df.to_markdown(index=False),
            "",
        ])

        best_row = comparison_df.iloc[0]
        lines.extend([
            "## Validation Leader",
            "",
            f"- **Top Evaluated Architecture (Validation):** `{best_row['architecture']}`",
            f"- **Quadratic Weighted Kappa (QWK):** {best_row['quadratic_weighted_kappa']}",
            f"- **Macro F1-Score:** {best_row['macro_f1']}",
            f"- **Accuracy:** {best_row['accuracy']}",
            f"- **Macro ROC-AUC:** {best_row['roc_auc_macro']}",
            "",
        ])

    if missing_architectures:
        lines.extend([
            "## Pending Architectures",
            "",
            "The following supported architectures have not yet been trained and evaluated:",
            "",
        ])
        for arch in missing_architectures:
            lines.append(f"- `{arch}` — run `python -m src.training.train --architecture {arch}`")
        lines.append("")

    if test_metrics:
        lines.extend([
            "## Final Untouched Test Split Evaluation",
            "",
            f"- **Selected Architecture:** `{test_metrics.get('architecture')}`",
            f"- **Test Samples:** {test_metrics.get('num_samples')}",
            f"- **Accuracy:** {test_metrics.get('accuracy')}",
            f"- **Quadratic Weighted Kappa (QWK):** {test_metrics.get('quadratic_weighted_kappa')}",
            f"- **Macro F1-Score:** {test_metrics.get('macro_f1')}",
            f"- **Weighted F1-Score:** {test_metrics.get('weighted_f1')}",
            f"- **Macro ROC-AUC:** {test_metrics.get('roc_auc_macro')}",
            "",
        ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_comparison(
    sync_db: bool = True,
    evaluate_best_on_test: bool = False,
) -> dict[str, Any]:
    """Compare all evaluated architectures and persist CSV, JSON, chart, and report artifacts."""
    df = collect_model_benchmarks(reports_dir=config.REPORTS_DIR, split="validation")
    evaluated = set(df["architecture"].tolist()) if not df.empty else set()
    missing = [arch for arch in config.SUPPORTED_ARCHITECTURES if arch not in evaluated]

    reports_dir = config.REPORTS_DIR
    figures_dir = config.FIGURES_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    csv_path = reports_dir / "model_comparison.csv"
    json_path = reports_dir / "model_comparison.json"
    chart_path = figures_dir / "model_comparison.png"
    md_path = config.PROJECT_ROOT / "reports" / "model_comparison_report.md"

    test_metrics = None
    if not df.empty:
        df.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(df.to_dict(orient="records"), f, indent=2)

        plot_model_comparison(df.to_dict(orient="records"), chart_path)
        LOGGER.info("Saved comparison CSV, JSON, and figure (%s).", chart_path)

        if sync_db:
            db = DatabaseManager()
            existing_benchmarks = db.get_model_benchmarks()
            for arch in df["architecture"]:
                metrics_file = reports_dir / f"{arch}_validation_metrics.json"
                with open(metrics_file, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
                already_logged = (
                    not existing_benchmarks.empty
                    and (
                        (existing_benchmarks["architecture"] == arch)
                        & (existing_benchmarks["split"] == "validation")
                        & (existing_benchmarks["quadratic_weighted_kappa"] == metrics.get("quadratic_weighted_kappa"))
                    ).any()
                )
                if not already_logged:
                    db.log_evaluation_metrics(metrics)

        if evaluate_best_on_test:
            best_arch = str(df.iloc[0]["architecture"])
            model_path = config.SAVED_MODELS_DIR / f"{best_arch}_final.keras"
            if model_path.is_file():
                test_metrics = evaluate_model(
                    model_or_path=model_path,
                    manifest_or_path=config.TEST_METADATA_PATH,
                    architecture=best_arch,
                    split_name="test",
                    save_outputs=True,
                )
                if sync_db:
                    DatabaseManager().log_evaluation_metrics(test_metrics)
            else:
                LOGGER.warning("Saved model %s not found; skipping test evaluation.", model_path)

    generate_comparison_report(
        comparison_df=df,
        missing_architectures=missing,
        output_md_path=md_path,
        test_metrics=test_metrics,
    )
    LOGGER.info("Model comparison report written to %s", md_path)

    return {
        "evaluated": list(evaluated),
        "missing": missing,
        "comparison_df": df,
        "test_metrics": test_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluated RetinaInsight models.")
    parser.add_argument(
        "--evaluate-best-on-test",
        action="store_true",
        help="Evaluate the top validation architecture on the untouched test split.",
    )
    parser.add_argument(
        "--no-db-sync",
        action="store_true",
        help="Skip syncing evaluation summaries to SQLite.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    result = run_comparison(
        sync_db=not args.no_db_sync,
        evaluate_best_on_test=args.evaluate_best_on_test,
    )
    if not result["comparison_df"].empty:
        print("\nModel Comparison (Validation):")
        print(result["comparison_df"].to_string(index=False))
    if result["missing"]:
        print("\nPending architectures (not yet trained):", ", ".join(result["missing"]))


if __name__ == "__main__":
    main()
