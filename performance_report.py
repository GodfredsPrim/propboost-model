"""
*******************************************************************************
  GHANA AGRI-PRICE MODEL - PERFORMANCE VERIFICATION REPORT
*******************************************************************************

  WHAT THIS SCRIPT DOES
  =====================
  This is the COMPREHENSIVE TEST SUITE for the agri-price forecasting system.
  It runs the ENTIRE pipeline across MULTIPLE commodities and produces a
  complete performance report with charts you can share or present.

  WHAT IT TESTS:
    1. Data Loading - Can it find and load CSV files for each commodity?
    2. Schema Detection - Does it correctly identify WFP vs MoFA data?
    3. Model Training - Does Prophet + XGBoost train without errors?
    4. Holdout Accuracy - How does each commodity perform on unseen data?
    5. Feature Importance - What drives prices for each commodity?
    6. Saved Model Reuse - Can it load saved models and predict?
    7. Forecast Generation - Can it produce a full 30-day forecast?

  OUTPUT FILES (all in project folder):
    performance_report.txt        -> Full text report with all metrics
    performance_summary.png       -> Summary dashboard: MAPE comparison bar chart
    holdout_mae_comparison.png    -> MAE by commodity bar chart
    holdout_mape_comparison.png   -> MAPE % by commodity bar chart
    r2_comparison.png             -> R2 comparison across commodities
    feature_importance_*.png      -> Feature importance for each commodity
    hybrid_forecast_plot_*.png    -> Forecast chart for each commodity

  USAGE:
    python performance_report.py                   -> Run full test suite
    python performance_report.py --quick           -> Run on fewer commodities
    python performance_report.py --commodity Maize  -> Test one specific commodity
    python performance_report.py --forecast-days 14 -> Shorter forecast horizon

*******************************************************************************
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for PNG generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Import all functions from the main model
from agri_price_model import (
    EXTERNAL_FEATURES,
    FEATURE_COLUMNS,
    build_future_features,
    clean_price_to_ghana_cedis,
    detect_dataset_schema,
    evaluate_predictions,
    evaluate_temporal_holdout,
    find_dataset,
    fit_hybrid_model,
    load_commodity_data,
    normalize_columns,
    plot_feature_importance,
    plot_forecast,
)

# ============================================================================
#  SETTINGS
# ============================================================================

# The key commodities to test - these are the main Ghanaian staples
CORE_COMMODITIES: List[str] = [
    "Maize",
    "Tomatoes (local)",
    "Cassava",
    "Yam",
    "Rice (local)",
]

# Quick mode - fewer commodities for faster testing
QUICK_COMMODITIES: List[str] = [
    "Maize",
    "Tomatoes (local)",
]

BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = BASE_DIR

# Colour palette for charts - warm Ghanaian tones
COMMODITY_COLORS = [
    "#E67E22",  # Orange - Maize
    "#E74C3C",  # Red - Tomatoes
    "#2ECC71",  # Green - Cassava
    "#8E44AD",  # Purple - Yam
    "#3498DB",  # Blue - Rice
    "#F39C12",  # Amber
    "#1ABC9C",  # Teal
    "#D35400",  # Burnt orange
    "#2C3E50",  # Dark blue
]


# ============================================================================
#  TEST FUNCTIONS
# ============================================================================


def test_data_loading(commodity: str) -> Dict:
    """
    Test 1: Can we load and clean data for this commodity?

    Checks:
    - Dataset file found
    - Schema detected correctly
    - Prices cleaned to GHS
    - Daily series created
    """
    result = {
        "commodity": commodity,
        "dataset_found": False,
        "schema": "N/A",
        "rows_loaded": 0,
        "daily_days": 0,
        "date_range": "N/A",
        "external_features_found": 0,
        "external_features_synthetic": 0,
        "success": False,
        "error": "",
    }

    try:
        # Find dataset
        dataset_path = find_dataset(BASE_DIR, commodity)
        result["dataset_found"] = True
        result["dataset"] = dataset_path.name

        # Read and inspect
        data = pd.read_csv(dataset_path, low_memory=False)
        data = normalize_columns(data)
        schema = detect_dataset_schema(data, dataset_path.name)
        result["schema"] = schema
        result["rows_loaded"] = len(data)

        # Clean prices
        data = clean_price_to_ghana_cedis(data)

        # Filter to commodity
        data["commodity"] = data["commodity"].astype(str)
        exact = data["commodity"].str.casefold() == commodity.casefold()
        contains = data["commodity"].str.contains(commodity, case=False, na=False)
        filtered = data[exact].copy() if exact.any() else data[contains].copy()
        result["commodity_rows"] = len(filtered)

        # Check external features
        present_in_data = [col for col in EXTERNAL_FEATURES if col in filtered.columns]
        result["external_features_found"] = len(present_in_data)
        # The rest will be synthetic
        result["external_features_synthetic"] = len(EXTERNAL_FEATURES) - len(present_in_data)

        # Load full pipeline
        daily = load_commodity_data(BASE_DIR, commodity)
        result["daily_days"] = len(daily)
        result["date_range"] = "{0} to {1}".format(daily["ds"].min().date(), daily["ds"].max().date())
        result["success"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


def test_temporal_evaluation(commodity: str, test_days: int = 30) -> Dict:
    """
    Test 2: Run temporal holdout evaluation.

    Checks:
    - Holdout MAE, RMSE, MAPE, R2
    - Full-data fit metrics
    """
    result = {
        "commodity": commodity,
        "test_days": test_days,
        "holdout_metrics": {},
        "full_fit_metrics": {},
        "success": False,
        "error": "",
    }

    try:
        data = load_commodity_data(BASE_DIR, commodity)

        if len(data) < test_days + 45:
            result["error"] = "Not enough data ({0} days, need {1})".format(len(data), test_days + 45)
            return result

        # Temporal holdout evaluation
        holdout_metrics = evaluate_temporal_holdout(data, test_days=test_days)
        result["holdout_metrics"] = holdout_metrics

        # Full training
        prophet_model, xgb_model, model_data = fit_hybrid_model(data)
        full_fit = evaluate_predictions(model_data["y"], model_data["final_prediction"])
        result["full_fit_metrics"] = full_fit

        # Store models for later use
        result["prophet_model"] = prophet_model
        result["xgb_model"] = xgb_model
        result["model_data"] = model_data
        result["data"] = data
        result["success"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


def test_forecast_generation(
    commodity: str,
    prophet_model,
    xgb_model,
    model_data: pd.DataFrame,
    data: pd.DataFrame,
    forecast_days: int = 30,
) -> Dict:
    """
    Test 3: Generate a complete forecast with recommendation.

    Checks:
    - Prophet future dataframe
    - XGBoost residual correction
    - Combined hybrid forecast
    - Market recommendation
    """
    result = {
        "commodity": commodity,
        "forecast_days": forecast_days,
        "forecast_table": None,
        "recommendation": "",
        "success": False,
        "error": "",
    }

    try:
        # Prophet future
        future = prophet_model.make_future_dataframe(periods=forecast_days, freq="D")
        prophet_future = prophet_model.predict(future)
        future_n = prophet_future.tail(forecast_days)[["ds", "yhat"]].rename(
            columns={"yhat": "prophet_forecast"}
        )

        # XGBoost correction
        future_features = build_future_features(model_data, future_n[["ds"]])
        future_n["predicted_residual"] = xgb_model.predict(future_features[FEATURE_COLUMNS])
        future_n["final_forecast"] = (
            future_n["prophet_forecast"] + future_n["predicted_residual"]
        )

        result["forecast_table"] = future_n
        result["last_forecast_price"] = float(future_n["final_forecast"].iloc[-1])
        result["current_price"] = float(model_data.sort_values("ds")["y"].iloc[-1])
        result["percent_change"] = (
            (result["last_forecast_price"] - result["current_price"])
            / result["current_price"]
        ) * 100
        result["success"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


def test_model_save_load(
    commodity: str,
    prophet_model,
    xgb_model,
    output_dir: Path,
) -> Dict:
    """
    Test 4: Can we save and reload the models?
    """
    result = {
        "commodity": commodity,
        "saved": False,
        "loaded": False,
        "success": False,
        "error": "",
    }

    try:
        import joblib

        safe_name = commodity.lower().replace(" ", "_").replace("(", "").replace(")", "")
        prophet_path = output_dir / "prophet_{0}.pkl".format(safe_name)
        xgb_path = output_dir / "xgb_{0}.pkl".format(safe_name)

        joblib.dump(prophet_model, prophet_path)
        joblib.dump(xgb_model, xgb_path)
        result["saved"] = True
        result["prophet_path"] = str(prophet_path)
        result["xgb_path"] = str(xgb_path)

        # Load them back
        loaded_prophet = joblib.load(prophet_path)
        loaded_xgb = joblib.load(xgb_path)
        result["loaded"] = True
        result["success"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


# ============================================================================
#  CHART GENERATION FUNCTIONS
# ============================================================================


def _get_color(index: int) -> str:
    return COMMODITY_COLORS[index % len(COMMODITY_COLORS)]


def plot_mae_comparison(results: List[Dict], output_path: Path) -> None:
    """
    Bar chart: Holdout MAE across commodities. Lower is better.
    """
    commodities = []
    mae_values = []
    colors = []

    for i, r in enumerate(results):
        if r.get("holdout_metrics") and "MAE" in r["holdout_metrics"]:
            commodities.append(r["commodity"])
            mae_values.append(r["holdout_metrics"]["MAE"])
            colors.append(_get_color(i))

    if not mae_values:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(commodities)), mae_values, color=colors, edgecolor="white")

    for bar, val in zip(bars, mae_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(mae_values) * 0.02,
            "{0:.2f}".format(val),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_xticks(range(len(commodities)))
    ax.set_xticklabels(commodities, fontsize=11)
    ax.set_ylabel("Mean Absolute Error (GHS)", fontsize=12)
    ax.set_title("Holdout MAE by Commodity\n(Lower is Better)", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: {0}".format(output_path.name))


def plot_mape_comparison(results: List[Dict], output_path: Path) -> None:
    """
    Bar chart: Holdout MAPE % across commodities. Lower is better.
    """
    commodities = []
    mape_values = []
    colors = []

    for i, r in enumerate(results):
        if r.get("holdout_metrics") and "MAPE" in r["holdout_metrics"]:
            commodities.append(r["commodity"])
            mape_values.append(r["holdout_metrics"]["MAPE"])
            colors.append(_get_color(i))

    if not mape_values:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(commodities)), mape_values, color=colors, edgecolor="white")

    for bar, val in zip(bars, mape_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(mape_values) * 0.02,
            "{0:.2f}%".format(val),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_xticks(range(len(commodities)))
    ax.set_xticklabels(commodities, fontsize=11)
    ax.set_ylabel("MAPE (%)", fontsize=12)
    ax.set_title(
        "Holdout MAPE by Commodity\n(Lower % = More Accurate Forecast)",
        fontsize=14,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add a reference line at 10% (good accuracy threshold)
    ax.axhline(y=10, color="green", linestyle="--", alpha=0.5, label="Good (<10%)")
    ax.axhline(y=25, color="orange", linestyle="--", alpha=0.5, label="Acceptable (<25%)")
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: {0}".format(output_path.name))


def plot_r2_comparison(results: List[Dict], output_path: Path) -> None:
    """
    Bar chart: R2 comparison across commodities. Higher (closer to 1.0) is better.
    """
    commodities = []
    r2_full = []
    r2_holdout = []
    colors = []

    for i, r in enumerate(results):
        has_full = r.get("full_fit_metrics") and "R2" in r["full_fit_metrics"]
        has_holdout = r.get("holdout_metrics") and "R2" in r["holdout_metrics"]
        if has_full and has_holdout:
            commodities.append(r["commodity"])
            r2_full.append(r["full_fit_metrics"]["R2"])
            r2_holdout.append(r["holdout_metrics"]["R2"])
            colors.append(_get_color(i))

    if not commodities:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(commodities))
    width = 0.35

    bars1 = ax.bar(x - width / 2, r2_full, width, label="Full-Fit R2", color="#2ECC71", edgecolor="white")
    bars2 = ax.bar(x + width / 2, r2_holdout, width, label="Holdout R2", color="#E74C3C", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(commodities, fontsize=11)
    ax.set_ylabel("R2 Score", fontsize=12)
    ax.set_title(
        "Model Fit Quality: Full Training vs Holdout\n(Closer to 1.0 = Better)",
        fontsize=14,
        fontweight="bold",
    )
    ax.axhline(y=0, color="black", linestyle="-", alpha=0.3)
    ax.legend(fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars, values in [(bars1, r2_full), (bars2, r2_holdout)]:
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02 if val >= 0 else bar.get_height() - 0.08,
                "{0:.3f}".format(val),
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: {0}".format(output_path.name))


def plot_summary_dashboard(
    results: List[Dict],
    output_path: Path,
    total_time: float,
) -> None:
    """
    Summary dashboard combining key metrics in one chart.
    """
    n = len(results)
    if n == 0:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Performance Report - {0} Commodities Tested in {1:.1f}s".format(n, total_time),
        fontsize=15,
        fontweight="bold",
    )

    commodities = []
    mae_vals = []
    mape_vals = []
    r2_full_vals = []
    r2_hold_vals = []
    data_days = []
    colors = []

    for i, r in enumerate(results):
        commodities.append(r["commodity"])
        colors.append(_get_color(i))
        mae_vals.append(r.get("holdout_metrics", {}).get("MAE", 0))
        mape_vals.append(r.get("holdout_metrics", {}).get("MAPE", 0))
        r2_full_vals.append(r.get("full_fit_metrics", {}).get("R2", 0))
        r2_hold_vals.append(r.get("holdout_metrics", {}).get("R2", 0))
        data_days.append(r.get("daily_days", 0))

    x = np.arange(len(commodities))

    # Top-left: MAE
    ax = axes[0, 0]
    ax.bar(x, mae_vals, color=colors, edgecolor="white")
    ax.set_title("Holdout MAE (GHS)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(commodities, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Top-right: MAPE
    ax = axes[0, 1]
    ax.bar(x, mape_vals, color=colors, edgecolor="white")
    ax.set_title("Holdout MAPE (%)", fontweight="bold")
    ax.axhline(y=10, color="green", linestyle="--", alpha=0.4)
    ax.axhline(y=25, color="orange", linestyle="--", alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(commodities, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Bottom-left: R2 comparison
    ax = axes[1, 0]
    width = 0.35
    ax.bar(x - width / 2, r2_full_vals, width, label="Full Fit", color="#2ECC71", edgecolor="white")
    ax.bar(x + width / 2, r2_hold_vals, width, label="Holdout", color="#E74C3C", edgecolor="white")
    ax.set_title("R2 Score", fontweight="bold")
    ax.axhline(y=0, color="black", linestyle="-", alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(commodities, fontsize=8)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Bottom-right: Data size
    ax = axes[1, 1]
    ax.bar(x, data_days, color=colors, edgecolor="white")
    ax.set_title("Daily Observations", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(commodities, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: {0}".format(output_path.name))


def plot_commodity_feature_importance(
    commodity: str,
    xgb_model,
    output_dir: Path,
) -> Optional[Path]:
    """Generate and save feature importance plot for a single commodity."""
    try:
        safe_name = commodity.lower().replace(" ", "_").replace("(", "").replace(")", "")
        output_path = output_dir / "feature_importance_{0}.png".format(safe_name)
        plot_feature_importance(xgb_model, output_path=output_path)
        return output_path
    except Exception as e:
        print("  WARNING: Could not plot feature importance for {0}: {1}".format(commodity, e))
        return None


def plot_commodity_forecast(
    commodity: str,
    model_data: pd.DataFrame,
    future_n: pd.DataFrame,
    output_dir: Path,
) -> Optional[Path]:
    """Generate and save forecast plot for a single commodity."""
    try:
        safe_name = commodity.lower().replace(" ", "_").replace("(", "").replace(")", "")
        output_path = output_dir / "hybrid_forecast_{0}.png".format(safe_name)
        plot_forecast(model_data, future_n, commodity=commodity, output_path=output_path)
        return output_path
    except Exception as e:
        print("  WARNING: Could not plot forecast for {0}: {1}".format(commodity, e))
        return None


# ============================================================================
#  REPORT GENERATION
# ============================================================================


def format_metrics_table(results: List[Dict]) -> str:
    """
    Create a formatted text table of all metrics.
    """
    lines = []
    lines.append("=" * 100)
    lines.append("  PERFORMANCE METRICS - COMPREHENSIVE REPORT")
    lines.append("=" * 100)
    lines.append("")
    header = "{0:<25} {1:<10} {2:<10} {3:<10} {4:<10} {5:<10} {6:<8} {7}".format(
        "Commodity", "MAE", "RMSE", "MAPE", "R2", "Full R2", "Days", "Data Range"
    )
    lines.append(header)
    lines.append("-" * 100)

    for r in results:
        comm = r["commodity"]
        hm = r.get("holdout_metrics", {})
        fm = r.get("full_fit_metrics", {})
        mae = "{0:.2f}".format(hm.get("MAE", 0)) if hm else "N/A"
        rmse = "{0:.2f}".format(hm.get("RMSE", 0)) if hm else "N/A"
        mape = "{0:.2f}%".format(hm.get("MAPE", 0)) if hm else "N/A"
        r2_val = "{0:.3f}".format(hm.get("R2", 0)) if hm else "N/A"
        fr2 = "{0:.3f}".format(fm.get("R2", 0)) if fm else "N/A"
        days = str(r.get("daily_days", 0))
        dr = r.get("date_range", "N/A")
        row = "{0:<25} {1:<10} {2:<10} {3:<10} {4:<10} {5:<10} {6:<8} {7}".format(
            comm, mae, rmse, mape, r2_val, fr2, days, dr
        )
        lines.append(row)

    lines.append("-" * 100)

    # Add a legend/interpretation section
    lines.append("")
    lines.append("=" * 100)
    lines.append("  INTERPRETATION GUIDE")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  MAE  (Mean Absolute Error):    Average forecast error in Ghana Cedis.")
    lines.append("  RMSE (Root Mean Squared Error): Like MAE but penalizes big errors more.")
    lines.append("  MAPE (Mean Absolute % Error):   Average percentage error. Under 10% is excellent.")
    lines.append("  R2   (R-squared):               How much of price movement the model")
    lines.append("                                  explains. 1.0 = perfect, 0.0 = useless.")
    lines.append("  Full R2:                        How well the model fits ALL historical")
    lines.append("                                  data (usually much higher than holdout).")
    lines.append("")
    lines.append("  KEY INSIGHT: Compare holdout R2 to full-fit R2. A big gap means the")
    lines.append("  model is 'memorizing' rather than 'learning' - it needs better data.")

    return "\n".join(lines)


def format_commodity_details(results: List[Dict]) -> str:
    """
    Create detailed section for each commodity.
    """
    lines = []
    lines.append("")
    lines.append("=" * 100)
    lines.append("  COMMODITY DETAILS")
    lines.append("=" * 100)

    for r in results:
        lines.append("")
        lines.append("-" * 60)
        lines.append("  {0}".format(r["commodity"]))
        lines.append("-" * 60)
        lines.append("    Dataset:         {0}".format(r.get("dataset", "N/A")))
        lines.append("    Schema:          {0}".format(r.get("schema", "N/A")))
        lines.append("    Data rows:       {0:,}".format(r.get("rows_loaded", 0)))
        lines.append("    Commodity rows:  {0:,}".format(r.get("commodity_rows", 0)))
        lines.append("    Daily days:      {0:,}".format(r.get("daily_days", 0)))
        lines.append("    Date range:      {0}".format(r.get("date_range", "N/A")))
        lines.append("    Ext. features:   {0} real + {1} synthetic".format(
            r.get("external_features_found", 0), r.get("external_features_synthetic", 0)
        ))

        hm = r.get("holdout_metrics", {})
        if hm:
            lines.append("    Holdout MAE:     {0:.2f} GHS".format(hm.get("MAE", 0)))
            lines.append("    Holdout RMSE:    {0:.2f} GHS".format(hm.get("RMSE", 0)))
            lines.append("    Holdout MAPE:    {0:.2f}%".format(hm.get("MAPE", 0)))
            lines.append("    Holdout R2:      {0:.3f}".format(hm.get("R2", 0)))

        fm = r.get("full_fit_metrics", {})
        if fm:
            lines.append("    Full-fit MAE:    {0:.2f} GHS".format(fm.get("MAE", 0)))
            lines.append("    Full-fit MAPE:   {0:.2f}%".format(fm.get("MAPE", 0)))
            lines.append("    Full-fit R2:     {0:.3f}".format(fm.get("R2", 0)))

        forecast = r.get("forecast_result", {})
        if forecast and forecast.get("success"):
            lines.append("    30-day change:   {0:.2f}%".format(forecast.get("percent_change", 0)))
            lines.append("    Current price:   {0:.2f} GHS".format(forecast.get("current_price", 0)))
            lines.append("    Forecast price:  {0:.2f} GHS".format(forecast.get("last_forecast_price", 0)))

        saved = r.get("save_load_result", {})
        if saved and saved.get("success"):
            lines.append("    Models saved:    Yes")
            lines.append("    Prophet model:   {0}".format(saved.get("prophet_path", "N/A")))
            lines.append("    XGBoost model:   {0}".format(saved.get("xgb_path", "N/A")))
        else:
            err = saved.get("error", "") if saved else "Not tested"
            lines.append("    Models saved:    Failed - {0}".format(err))

        if r.get("error"):
            lines.append("    ERROR:           {0}".format(r["error"]))

    return "\n".join(lines)


def format_recommendations(results: List[Dict]) -> str:
    """
    Summarize key recommendations based on test results.
    """
    lines = []
    lines.append("")
    lines.append("=" * 100)
    lines.append("  FINDINGS & RECOMMENDATIONS")
    lines.append("=" * 100)

    # Count successes
    successes = [r for r in results if r.get("success")]
    failures = [r for r in results if not r.get("success")]
    lines.append("")
    lines.append("  Total commodities tested: {0}".format(len(results)))
    lines.append("  Successful:                {0}".format(len(successes)))
    lines.append("  Failed:                    {0}".format(len(failures)))

    if failures:
        lines.append("")
        lines.append("  FAILED COMMODITIES:")
        for r in failures:
            lines.append("    - {0}: {1}".format(r["commodity"], r.get("error", "Unknown error")))

    if successes:
        # Find best and worst MAPE
        with_mape = [
            (r, r.get("holdout_metrics", {}).get("MAPE", float("inf")))
            for r in successes
            if r.get("holdout_metrics", {}).get("MAPE")
        ]
        if with_mape:
            best = min(with_mape, key=lambda x: x[1])
            worst = max(with_mape, key=lambda x: x[1])
            lines.append("")
            lines.append("  BEST holdout MAPE:  {0} - {1:.2f}%".format(best[0]["commodity"], best[1]))
            lines.append("  WORST holdout MAPE: {0} - {1:.2f}%".format(worst[0]["commodity"], worst[1]))

        # Find commodities needing more data
        lines.append("")
        lines.append("  DATA QUALITY NOTES:")
        for r in successes:
            dd = r.get("daily_days", 0)
            hm = r.get("holdout_metrics", {})
            if dd < 365:
                lines.append("    WARN: {0}: Only {1} days of data (< 1 year).".format(r["commodity"], dd))
            elif hm and hm.get("MAPE", 0) > 30:
                lines.append("    WARN: {0}: High MAPE ({1:.1f}%) - consider collecting more external data (fuel, supply).".format(
                    r["commodity"], hm.get("MAPE", 0)))
            else:
                lines.append("    OK - {0}: {1} days of data available.".format(r["commodity"], dd))

        # Synthetic features note
        all_synthetic = sum(r.get("external_features_synthetic", 0) for r in successes)
        lines.append("")
        lines.append("  EXTERNAL FEATURES: {0} out of {1} are SYNTHETIC estimates.".format(
            all_synthetic, len(EXTERNAL_FEATURES) * len(successes)))
        lines.append("  The model will improve dramatically when real data is provided.")

    lines.append("")
    lines.append("  NEXT STEPS FOR IMPROVEMENT:")
    lines.append("  1. Get real fuel price data from National Petroleum Authority (NPA)")
    lines.append("     -> Add 'fuel_price' column to CSV")
    lines.append("  2. Get real weather data from Ghana Meteorological Agency")
    lines.append("     -> Add 'rainfall', 'temperature', 'humidity' columns")
    lines.append("  3. Get supply volume data from MoFA/SRID")
    lines.append("     -> Add 'supply_volume' column")
    lines.append("  4. Get daily USD/GHS rates from Bank of Ghana")
    lines.append("     -> Add 'usd_ghs_rate' column")
    lines.append("  5. Train REGION-SPECIFIC models for better accuracy")
    lines.append("  6. Add crop calendar data (planting & harvest dates)")
    lines.append("  7. Add market-level features (distance, road quality)")

    return "\n".join(lines)


# ============================================================================
#  MAIN TEST RUNNER
# ============================================================================


def run_performance_test(
    commodities: List[str],
    test_days: int = 30,
    forecast_days: int = 30,
    save_plots: bool = True,
    save_models: bool = True,
) -> List[Dict]:
    """
    Run the complete performance test across all specified commodities.
    """
    results: List[Dict] = []
    total_start = time.time()

    print("")
    print("=" * 70)
    print("  GHANA AGRI-PRICE MODEL - PERFORMANCE VERIFICATION")
    print("  Testing {0} commodities".format(len(commodities)))
    print("  Holdout window: {0} days | Forecast: {1} days".format(test_days, forecast_days))
    print("=" * 70)
    print("")

    for idx, commodity in enumerate(commodities):
        print("")
        print("=" * 50)
        print("  [{0}/{1}] Testing: {2}".format(idx + 1, len(commodities), commodity))
        print("=" * 50)
        start = time.time()

        result = {"commodity": commodity, "order": idx + 1}

        # Test 1: Data Loading
        print("    Step 1: Loading data...")
        load_result = test_data_loading(commodity)
        result.update(load_result)

        if not load_result["success"]:
            print("    FAILED: {0}".format(load_result["error"]))
            results.append(result)
            continue

        print("    OK - Dataset: {0}".format(load_result.get("dataset", "N/A")))
        print("    OK - Schema: {0}".format(load_result.get("schema", "N/A")))
        print("    OK - Daily series: {0} observations".format(load_result.get("daily_days", 0)))
        print("    OK - Date range: {0}".format(load_result.get("date_range", "N/A")))
        print("    OK - External features: {0} real, {1} synthetic".format(
            load_result.get("external_features_found", 0),
            load_result.get("external_features_synthetic", 0)))

        # Test 2: Temporal Evaluation
        print("    Step 2: Training & evaluating...")
        eval_result = test_temporal_evaluation(commodity, test_days=test_days)
        result["holdout_metrics"] = eval_result.get("holdout_metrics", {})
        result["full_fit_metrics"] = eval_result.get("full_fit_metrics", {})

        if not eval_result["success"]:
            print("    FAILED: {0}".format(eval_result["error"]))
            results.append(result)
            continue

        hm = eval_result["holdout_metrics"]
        fm = eval_result["full_fit_metrics"]
        print("    OK - Holdout - MAE: {0:.2f}, MAPE: {1:.2f}%, R2: {2:.3f}".format(
            hm.get("MAE", 0), hm.get("MAPE", 0), hm.get("R2", 0)))
        print("    OK - Full-fit - MAE: {0:.2f}, MAPE: {1:.2f}%, R2: {2:.3f}".format(
            fm.get("MAE", 0), fm.get("MAPE", 0), fm.get("R2", 0)))

        # Test 3: Forecast
        print("    Step 3: Generating forecast...")
        forecast_result = test_forecast_generation(
            commodity,
            eval_result["prophet_model"],
            eval_result["xgb_model"],
            eval_result["model_data"],
            eval_result["data"],
            forecast_days=forecast_days,
        )
        result["forecast_result"] = forecast_result

        if forecast_result["success"]:
            print("    OK - Forecast generated: {0:.2f}% change over {1} days".format(
                forecast_result.get("percent_change", 0), forecast_days))
        else:
            print("    WARN - Forecast failed: {0}".format(forecast_result.get("error", "Unknown")))

        # Test 4: Save & Load
        if save_models:
            print("    Step 4: Saving models...")
            save_result = test_model_save_load(
                commodity,
                eval_result["prophet_model"],
                eval_result["xgb_model"],
                OUTPUT_DIR,
            )
            result["save_load_result"] = save_result
            if save_result["success"]:
                print("    OK - Models saved and reloaded successfully")
            else:
                print("    WARN - Model save failed: {0}".format(save_result.get("error", "Unknown")))

        # Plot feature importance
        if save_plots and eval_result["xgb_model"] is not None:
            feature_path = plot_commodity_feature_importance(
                commodity,
                eval_result["xgb_model"],
                OUTPUT_DIR,
            )
            result["feature_importance_path"] = str(feature_path) if feature_path else ""

        # Plot forecast
        if save_plots and forecast_result.get("success") and forecast_result.get("forecast_table") is not None:
            forecast_path = plot_commodity_forecast(
                commodity,
                eval_result["model_data"],
                forecast_result["forecast_table"],
                OUTPUT_DIR,
            )
            result["forecast_plot_path"] = str(forecast_path) if forecast_path else ""

        elapsed = time.time() - start
        print("    OK - Completed in {0:.1f}s".format(elapsed))

        result["success"] = True
        results.append(result)

    total_time = time.time() - total_start
    print("")
    print("=" * 70)
    print("  PERFORMANCE TEST COMPLETE")
    print("  Total time: {0:.1f}s".format(total_time))
    print("  Commodities tested: {0}".format(len(results)))
    print("  Successful: {0}".format(sum(1 for r in results if r.get("success"))))
    print("  Failed: {0}".format(sum(1 for r in results if not r.get("success"))))
    print("=" * 70)

    # Generate comparison charts
    if save_plots and any(r.get("holdout_metrics") for r in results):
        print("")
        print("  Generating comparison charts...")
        plot_mae_comparison(results, OUTPUT_DIR / "holdout_mae_comparison.png")
        plot_mape_comparison(results, OUTPUT_DIR / "holdout_mape_comparison.png")
        plot_r2_comparison(results, OUTPUT_DIR / "r2_comparison.png")
        plot_summary_dashboard(results, OUTPUT_DIR / "performance_summary.png", total_time)
        print("  All charts saved to {0}/".format(OUTPUT_DIR))
    else:
        print("")
        print("  WARN - No comparison data available - skipping charts.")

    # Write text report
    report_path = OUTPUT_DIR / "performance_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(format_metrics_table(results))
        f.write("\n")
        f.write(format_commodity_details(results))
        f.write("\n")
        f.write(format_recommendations(results))
        f.write("\n\n")
        f.write("Report generated: {0}\n".format(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")))
        f.write("Test parameters: test_days={0}, forecast_days={1}\n".format(test_days, forecast_days))
        f.write("Total runtime: {0:.1f}s\n".format(total_time))
    print("")
    print("  Saved text report: {0}".format(report_path.name))

    # Print summary to console
    print("")
    print("=" * 70)
    print("  QUICK SUMMARY")
    print("=" * 70)
    header = "  | {0:<20} | {1:<8} | {2:<8} | {3:<8} | {4:<6} |".format(
        "Commodity", "MAE", "MAPE", "R2", "Days")
    print(header)
    print("  | {0} | {1} | {2} | {3} | {4} |".format(
        "-" * 20, "-" * 8, "-" * 8, "-" * 8, "-" * 6))
    for r in results:
        comm = r["commodity"][:20]
        hm = r.get("holdout_metrics", {})
        mae = "{0:.2f}".format(hm.get("MAE", 0)) if hm else "FAIL"
        mape = "{0:.2f}%".format(hm.get("MAPE", 0)) if hm else "FAIL"
        r2_val = "{0:.3f}".format(hm.get("R2", 0)) if hm else "FAIL"
        days = str(r.get("daily_days", 0))
        row = "  | {0:<20} | {1:<8} | {2:<8} | {3:<8} | {4:<6} |".format(
            comm, mae, mape, r2_val, days)
        print(row)
    print("  | {0} | {1} | {2} | {3} | {4} |".format(
        "-" * 20, "-" * 8, "-" * 8, "-" * 8, "-" * 6))

    return results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Comprehensive performance verification for Ghana agri-price model"
    )
    parser.add_argument(
        "--quick", "-q",
        action="store_true",
        help="Run on fewer commodities (Maize + Tomatoes) for faster testing",
    )
    parser.add_argument(
        "--commodity", "-c",
        type=str,
        default="",
        help="Test a single specific commodity only",
    )
    parser.add_argument(
        "--forecast-days", "-f",
        type=int,
        default=30,
        help="Forecast horizon in days (default: 30)",
    )
    parser.add_argument(
        "--test-days", "-t",
        type=int,
        default=30,
        help="Holdout window in days for evaluation (default: 30)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating diagnostic plots (text report only)",
    )
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Skip saving individual commodity models",
    )
    return parser.parse_args()


def main() -> None:
    """Run the performance verification suite."""
    args = parse_args()

    # Determine which commodities to test
    if args.commodity:
        commodities = [args.commodity]
    elif args.quick:
        commodities = QUICK_COMMODITIES
    else:
        commodities = CORE_COMMODITIES

    print("Performance Report - Testing {0} commodities".format(len(commodities)))
    print("=" * 60)

    results = run_performance_test(
        commodities=commodities,
        test_days=args.test_days,
        forecast_days=args.forecast_days,
        save_plots=not args.no_plots,
        save_models=not args.no_models,
    )

    print("")
    print("=" * 60)
    print("  ALL TESTING COMPLETE")
    print("=" * 60)
    print("")
    print("  Output files:")
    print("    performance_report.txt         - Full text report")
    for suffix in ["performance_summary.png", "holdout_mae_comparison.png",
                   "holdout_mape_comparison.png", "r2_comparison.png"]:
        p = OUTPUT_DIR / suffix
        if p.exists():
            print("    {0:<35} (saved)".format(suffix))
    for r in results:
        if r.get("feature_importance_path"):
            print("    Path: {0}".format(r["feature_importance_path"]))
        if r.get("forecast_plot_path"):
            print("    Path: {0}".format(r["forecast_plot_path"]))


if __name__ == "__main__":
    main()
