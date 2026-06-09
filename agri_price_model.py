"""
*******************************************************************************
  GHANA AGRICULTURAL COMMODITY PRICE FORECASTER
  (Prophet + XGBoost Hybrid Model)
*******************************************************************************

  WHAT THIS SYSTEM DOES (Plain English)
  ======================================
  This is a computer program that forecasts (predicts) the price of farm goods
  in Ghana — things like tomatoes, maize, yam, rice, and cassava. It uses TWO
  different machine-learning models working together, like two experts who
  correct each other's mistakes.

  HOW IT WORKS (Simple Explanation)
  ==================================
  1. It reads historical price data from CSV files (WFP, MoFA/SRID).
  2. It cleans the data: fixes date formats, removes wrong entries, converts
     everything to Ghana Cedis (GHS).
  3. It creates features (explanatory factors) like:
       - Weather: rainfall, temperature, humidity
       - Economy: fuel prices, inflation, currency exchange rate (USD/GHS)
       - Market: supply volume, how prices changed recently, price shocks
       - Calendar: month, week, quarter (because farming is seasonal)
  4. Two models learn from this data:
       - MODEL 1 (Prophet) — learns the big patterns: long-term trend, the
         planting/harvest seasons, and weekly market cycles.
       - MODEL 2 (XGBoost) — learns the SMALL corrections that Prophet
         misses, using weather, fuel cost, and market supply data.
  5. It tests itself by pretending the last 30 days haven't happened yet,
     forecasting them, and measuring how wrong it was.
  6. It then forecasts the NEXT 30 days and tells you:
       - "Hold your produce" (prices are going up)
       - "Sell your produce now" (prices are going down)
       - "Market is stable" (no big change expected)
  7. It saves the trained models so you can reuse them later without
     retraining.

  IMPORTANT: Many features are currently ESTIMATED (synthetic) because we
  don't yet have the real data. See the comments in the
  `add_fallback_external_features()` function for what real data you should
  collect to make the model more accurate.

  RUNNING THE SYSTEM
  ==================
      python agri_price_model.py                              # Default: Tomato
      python agri_price_model.py --commodity Maize             # Forecast maize
      python agri_price_model.py --commodity Rice --show-importance  # Show what drives prices
      python agri_price_model.py --help                        # See all options

*******************************************************************************
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import xgboost as xgb
except ImportError as exc:
    raise ImportError(
        "The xgboost package is required. Install it with: python -m pip install xgboost"
    ) from exc


# ============================================================================
#  FEATURE GROUPS (Explanatory Factors)
# ============================================================================
#
# Below are the different pieces of information (features) the model uses to
# make its price predictions. Think of them as the "ingredients" the model
# mixes together to arrive at a price forecast.
#
# There are three groups:
#   1. EXTERNAL FEATURES — outside factors like weather and economy
#   2. ENGINEERED FEATURES — math derived from recent prices
#   3. SHOCK FEATURES — signals that something unusual is happening
#
#  CURRENT PROBLEM: Most of the EXTERNAL features are currently ESTIMATED
#  using rough formulas because we don't have the actual data yet. The model
#  runs fine, but it would be FAR MORE ACCURATE if you could get the REAL data
#  from these Ghanaian sources:
#
#    FEATURE              | REAL DATA SOURCE IN GHANA
#    ---------------------|--------------------------------------------------
#    rainfall             | Ghana Meteorological Agency or CHIRPS satellite
#    temperature          | Ghana Meteorological Agency
#    humidity             | Ghana Meteorological Agency
#    fuel_price           | National Petroleum Authority (NPA) — weekly pump prices
#    supply_volume        | MoFA/SRID — tonnes arriving at each market
#    inflation_rate       | Already using FAOSTAT CPI (good source)
#    usd_ghs_rate         | Bank of Ghana — daily forex rate
#
#  HOW TO ADD REAL DATA: Simply include these columns in your CSV file
#  (commodity_prices.csv or any of the WFP/MoFA files). The code will detect
#  them automatically and use the real values instead of the estimated ones.
# ============================================================================


# --- Group 1: EXTERNAL FEATURES (Outside factors) ---------------------------
#
# These are things that happen OUTSIDE the market but affect prices.
#
#  rain, temperature, humidity  → affect how well crops grow
#  fuel_price                   → affects transport cost to bring goods to market
#  inflation_rate               → when money loses value, prices go up
#  usd_ghs_rate                 → Ghana imports很多东西; when cedi falls, prices rise
#  supply_volume                → how much of the crop is available (more supply = lower price)
#
# NOTE: Currently rainfall, temperature, humidity, fuel_price, and supply_volume
# are all ESTIMATED (synthetic) — they use rough seasonal guesses, not real data.
# The model will improve dramatically when you replace these with REAL measurements.

EXTERNAL_FEATURES: List[str] = [
    "rainfall",
    "temperature",
    "humidity",
    "fuel_price",
    "inflation_rate",
    "usd_ghs_rate",
    "supply_volume",
]


# --- Group 2: ENGINEERED FEATURES (Math from recent prices) ------------------
#
# These are numbers we CALCULATE from the recent price history. They help the
# model understand short-term momentum and seasonal patterns.
#
#  month, week, quarter        → calendar info (farming is seasonal!)
#  lag_1                       → the price YESTERDAY
#  lag_7                       → the price ONE WEEK AGO
#  lag_14                      → the price TWO WEEKS AGO
#  rolling_mean_7              → average price over the LAST WEEK
#  rolling_mean_30             → average price over the LAST MONTH
#
# Think of "lags" as memory — the model remembers what prices were doing
# recently. "Rolling means" are like smooth trend lines on a chart.

ENGINEERED_FEATURES: List[str] = [
    "month",
    "week",
    "quarter",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_30",
]


# --- Group 3: SHOCK FEATURES (Unusual events) --------------------------------
#
# These detect when something ABNORMAL is happening in the market. They act
# like an alarm system that warns the model: "Pay attention, something is
# different today!"
#
#  price_change_1d, _7d, _30d  → how much price changed in 1 day, 1 week, 1 month
#  volatility_7, _30           → how jumpy/erratic prices have been
#  price_shock_score           → is today's price change unusually big? (shock = yes!)
#  price_shock_flag            → a simple yes/no: "Is this a shock?"
#  rainfall_anomaly            → has it rained more or less than normal for this month?
#  fuel_price_change           → how much fuel prices moved
#  inflation_change            → how much inflation changed
#  fx_change                   → how much the cedi-dollar rate moved
#  external_shock_index        → an overall "weirdness score" combining all the above
#
# These help the model understand that a price spike from a sudden storm or
# fuel shortage is different from normal seasonal price movement.

SHOCK_FEATURES: List[str] = [
    "price_change_1d",
    "price_change_7d",
    "price_change_30d",
    "volatility_7",
    "volatility_30",
    "price_shock_score",
    "price_shock_flag",
    "rainfall_anomaly",
    "fuel_price_change",
    "inflation_change",
    "fx_change",
    "external_shock_index",
]


# --- Combined list of ALL features used by the XGBoost model -----------------
FEATURE_COLUMNS: List[str] = EXTERNAL_FEATURES + ENGINEERED_FEATURES + SHOCK_FEATURES


# ============================================================================
#  SETTINGS & COMMAND-LINE OPTIONS
# ============================================================================

# Default commodity to forecast if you don't specify one
DEFAULT_COMMODITY: str = "Tomato"

# The list of files the program checks for price data. It automatically picks
# the one that has the most information about your chosen commodity.
DATASET_CANDIDATES: Tuple[str, ...] = (
    "commodity_prices.csv",
    "srid_mofa_commodity_prices.csv",
    "wfp_food_prices_gha_latest.csv",
    "wfp_food_prices_gha_merged.csv",
    "wfp_food_prices_gha_fresh.csv",
    "wfp_food_prices_gha.csv",
)


# ---------------------------------------------------------------------------
#  parse_args — Understand what the user wants to do
# ---------------------------------------------------------------------------
# This handles the command-line options like --commodity Maize. If the user
# runs the program without any options, it uses the defaults (Tomato, 30 days).
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the hybrid forecasting pipeline."""
    parser = argparse.ArgumentParser(
        description="Hybrid Prophet + XGBoost agricultural commodity price forecasting for Ghana"
    )
    parser.add_argument(
        "--commodity", "-c",
        default=DEFAULT_COMMODITY,
        help=f"Commodity name to forecast (default: {DEFAULT_COMMODITY})",
    )
    parser.add_argument(
        "--forecast-days", "-f",
        type=int,
        default=30,
        help="Number of days to forecast ahead (default: 30)",
    )
    parser.add_argument(
        "--test-days", "-t",
        type=int,
        default=30,
        help="Number of most recent days to hold out for temporal evaluation (default: 30)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("."),
        help="Output directory for saved models, plots, and reports (default: current dir)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the forecast plot",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run temporal holdout evaluation only; skip full retraining and model saving",
    )
    parser.add_argument(
        "--from-saved",
        action="store_true",
        help="Load previously saved prophet_model.pkl and xgb_model.pkl instead of retraining",
    )
    parser.add_argument(
        "--show-importance",
        action="store_true",
        help="Plot and print XGBoost feature importance after training",
    )
    return parser.parse_args(argv)


# ============================================================================
#  STEP 1: DATA LOADING & CLEANING
# ============================================================================
#
# This section handles finding the right file, reading the data, fixing column
# names, converting prices to Ghana Cedis, removing bad entries, and creating
# estimated external features when real data is not available.
# ============================================================================


def find_dataset(base_dir: Path, commodity: str) -> Path:
    """
    Find the BEST available file for the commodity you want to forecast.

    PLAIN ENGLISH: The program looks at all the CSV files in the folder and
    picks the one that has the most price entries for, say, "Maize" or "Tomato".
    It prefers the file called "commodity_prices.csv" if that exists and has
    the right data, otherwise it falls back to the WFP or MoFA files.

    HOW IT WORKS: It gives each file a score based on:
      - How many rows match your commodity (e.g., "Tomato")
      - How many unique dates it covers
      - Bonus points for using the standard "commodity_prices.csv" file
    The file with the highest score wins.
    """
    scored_paths: List[Tuple[int, int, Path]] = []

    for filename in DATASET_CANDIDATES:
        path = base_dir / filename
        if not path.exists():
            continue

        try:
            sample = pd.read_csv(path, low_memory=False)
            sample = normalize_columns(sample)
        except Exception:
            continue

        if "commodity" not in sample.columns:
            continue

        sample["commodity"] = sample["commodity"].astype(str)
        exact = sample["commodity"].str.casefold() == commodity.casefold()
        contains = sample["commodity"].str.contains(commodity, case=False, na=False)
        match_count = int(exact.sum() if exact.any() else contains.sum())
        if match_count == 0:
            continue

        unique_dates = 0
        if "date" in sample.columns:
            dates = pd.to_datetime(sample["date"], errors="coerce", dayfirst=True)
            unique_dates = int(dates.nunique())

        schema_bonus = 1_000_000 if filename == "commodity_prices.csv" else 0
        scored_paths.append((schema_bonus + match_count, unique_dates, path))

    if scored_paths:
        scored_paths.sort(reverse=True)
        return scored_paths[0][2]

    raise FileNotFoundError(
        "No supported dataset was found. Add commodity_prices.csv to this folder."
    )


def normalize_columns(data: pd.DataFrame) -> pd.DataFrame:
    """
    Fix column names so they match what this program expects.

    PLAIN ENGLISH: Different data sources (WFP, MoFA, custom files) use
    different column names. For example, one file might call the date column
    "Date" while another calls it "date". This function renames them all to a
    standard format so the rest of the program doesn't get confused.

    It also removes rows where the date column starts with "#" — these are
    comment/metadata rows that sometimes appear in WFP files.
    """
    data = data.copy()
    data.columns = [str(col).strip() for col in data.columns]

    rename_map: Dict[str, str] = {
        "Date": "date",
        "Market": "market",
        "Price": "price",
        "admin1": "region",
        "admin2": "district",
    }
    data = data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns})

    # Some WFP files contain a metadata row where date is "#date"; remove it.
    if "date" in data.columns:
        data = data[~data["date"].astype(str).str.startswith("#", na=False)]

    return data


def detect_dataset_schema(data: pd.DataFrame, dataset_name: str) -> str:
    """
    Identify which type of data file this is.

    PLAIN ENGLISH: The program can work with different data formats:
      - The "standard" format: has date, commodity, market, region, price
        plus columns for weather, fuel, etc. (the ideal format)
      - MoFA/SRID format: Ghana's Ministry of Food and Agriculture format
      - WFP format: World Food Programme format (has usdprice, currency, admin1, admin2)
      - Generic: any other format the program hasn't seen before

    Knowing the format helps the program explain what's happening when you
    run it — it prints "Detected dataset schema: ..." so you know which
    format was found.
    """
    columns = set(data.columns)
    expected_columns = {
        "date",
        "commodity",
        "market",
        "region",
        "price",
        *EXTERNAL_FEATURES,
    }
    if expected_columns.issubset(columns):
        return "expected commodity_prices.csv schema"
    if {"source", "district", "Type"}.intersection(columns) and {"market", "price"}.intersection(
        columns
    ):
        return "SRID/MoFA Ghana market price schema"
    if {"usdprice", "currency", "admin1", "admin2"}.issubset(columns):
        return "WFP Ghana food price schema"
    return f"generic CSV schema from {dataset_name}"


def clean_price_to_ghana_cedis(data: pd.DataFrame) -> pd.DataFrame:
    """
    Convert all prices to Ghana Cedis (GHS).

    PLAIN ENGLISH: Some WFP data files record prices in different currencies
    or include both a local price and a USD price. This function:
      1. Makes sure the price column is a number (not text).
      2. If there's no "currency" column, it assumes prices are already in GHS.
      3. If there IS a currency column and USD prices, it calculates the
         exchange rate from the data itself and converts non-GHS prices.
      4. It stores the result in a column called "price_ghs".

    This is important because you can't compare prices in different currencies
    — everything must be in Ghana Cedis.
    """
    data = data.copy()
    data["price"] = pd.to_numeric(data["price"], errors="coerce")

    if "currency" not in data.columns:
        data["price_ghs"] = data["price"]
        data["currency"] = "GHS"
        return data

    data["currency"] = data["currency"].astype(str).str.upper().str.strip()
    data["price_ghs"] = data["price"]

    if "usdprice" in data.columns:
        data["usdprice"] = pd.to_numeric(data["usdprice"], errors="coerce")
        observed_rate = (data["price"] / data["usdprice"]).replace([np.inf, -np.inf], np.nan)
        observed_rate = observed_rate.where(observed_rate.between(1, 30))
        fallback_rate = observed_rate.median()

        if pd.notna(fallback_rate):
            non_ghs = data["currency"].ne("GHS") & data["usdprice"].notna()
            data.loc[non_ghs, "price_ghs"] = data.loc[non_ghs, "usdprice"] * fallback_rate

    return data


def clip_extreme_prices(data: pd.DataFrame) -> pd.DataFrame:
    """
    Remove impossible prices and gently limit extreme ones.

    PLAIN ENGLISH: Sometimes the data contains errors — like a price of
    "1000 GHS" for one tomato when it should be "10 GHS". This function:
      1. Removes prices that are zero or negative (impossible).
      2. Finds the top 0.5% and bottom 0.5% of prices.
      3. Gently "clips" those extremes down to a reasonable range.

    The clipping is gentle (not deleting the data) because sometimes extreme
    prices are REAL — like during a flood or shortage. We just prevent them
    from distorting the model's learning.
    """
    data = data.copy()
    data = data[data["price_ghs"].gt(0)]

    lower = data["price_ghs"].quantile(0.005)
    upper = data["price_ghs"].quantile(0.995)
    if pd.notna(lower) and pd.notna(upper) and lower < upper:
        data["price_ghs"] = data["price_ghs"].clip(lower=lower, upper=upper)

    return data


# ============================================================================
#  SYNTHETIC FEATURES (Estimated from rough formulas)
# ============================================================================
#
#  IMPORTANT SECTION FOR NON-CODERS TO UNDERSTAND
#
# The function below creates ESTIMATED values for features like rainfall,
# temperature, fuel price, and supply volume when the real data is not
# available. These estimates are BETTER THAN NOTHING but they are NOT ACCURATE
# enough to make reliable price forecasts.
#
# The code that creates these fake values is clearly marked with comments
# like "THIS IS A FALLBACK ESTIMATE". Each one also explains WHERE you can
# get the REAL data from.
#
#  TO MAKE THE MODEL ACCURATE, YOU MUST REPLACE THESE ESTIMATES WITH
#  REAL DATA. Here is exactly what you need:
#
#  REAL RAINFALL DATA
#  ------------------
#  Source: Ghana Meteorological Agency (GMet) or CHIRPS satellite data
#  What to get: Daily rainfall in millimeters (mm) per region
#  How to add: Add a column called "rainfall" to your CSV file
#
#  REAL TEMPERATURE DATA
#  ---------------------
#  Source: Ghana Meteorological Agency or ERA5 climate data
#  What to get: Daily average temperature in Celsius per region
#  How to add: Add a column called "temperature"
#
#  REAL HUMIDITY DATA
#  ------------------
#  Source: Ghana Meteorological Agency
#  What to get: Daily relative humidity percentage per region
#  How to add: Add a column called "humidity"
#
#  REAL FUEL PRICE DATA (This is the MOST IMPORTANT one!)
#  ------------------------------------------------------
#  Source: National Petroleum Authority (NPA) Ghana
#  Website: https://www.npa.gov.gh/
#  What to get: Weekly petrol and diesel pump prices
#  Why it matters: Fuel price was the #1 most important feature for Maize!
#                  Transport cost is a huge part of food prices in Ghana.
#  How to add: Add a column called "fuel_price"
#
#  REAL SUPPLY VOLUME DATA
#  -----------------------
#  Source: Ministry of Food and Agriculture (MoFA) / SRID
#  What to get: Weekly or daily tonnes of each commodity arriving at
#               major markets (Techiman, Kumasi, Accra, etc.)
#  Why it matters: Supply volume was the #2 feature for Tomato!
#                  When more food comes to market, prices drop.
#  How to add: Add a column called "supply_volume"
#
#  REAL EXCHANGE RATE DATA
#  -----------------------
#  Source: Bank of Ghana (BoG)
#  Website: https://www.bog.gov.gh/
#  What to get: Daily USD/GHS interbank exchange rate
#  How to add: Add a column called "usd_ghs_rate"
#
#  INFLATION DATA
#  --------------
#  Source: FAOSTAT (already included as faostat_cpi_ghana.csv)
#  Status: Already working — the code reads this file automatically
#
# ============================================================================


def load_fuel_prices(base_dir: Path) -> pd.Series:
    """
    Load real fuel price data from the ghana_fuel_prices.csv file.

    PLAIN ENGLISH: If you have downloaded fuel price data from the National
    Petroleum Authority (NPA) and saved it in the ghana_fuel_prices.csv file,
    this function reads it and prepares it for use by the model.

    The file should have two columns:
      - date: The date the fuel price took effect (DD/MM/YYYY format)
      - fuel_price: Petrol pump price in GHS per litre

    Returns
    -------
    A pandas Series with a datetime index and fuel_price values, or
    an empty Series if the file doesn't exist or can't be read.
    """
    fuel_path = base_dir / "ghana_fuel_prices.csv"
    if not fuel_path.exists():
        print("  Fuel price file not found: ghana_fuel_prices.csv (using synthetic estimate)")
        return pd.Series(dtype=float)

    try:
        fuel_data = pd.read_csv(fuel_path, low_memory=False)
        # Remove comment rows (lines starting with # or empty)
        fuel_data = fuel_data[~fuel_data.iloc[:, 0].astype(str).str.startswith("#", na=False)]
        fuel_data = fuel_data.dropna(subset=["date", "fuel_price"])

        if fuel_data.empty:
            print("  Fuel price file is empty (no data rows found)")
            return pd.Series(dtype=float)

        fuel_data["date"] = pd.to_datetime(fuel_data["date"], errors="coerce", dayfirst=True)
        fuel_data["fuel_price"] = pd.to_numeric(fuel_data["fuel_price"], errors="coerce")
        fuel_data = fuel_data.dropna(subset=["date", "fuel_price"])

        # Remove any comment rows that might still be in the data
        fuel_data = fuel_data.dropna()

        if fuel_data.empty:
            print("  Fuel price data could not be parsed (using synthetic estimate)")
            return pd.Series(dtype=float)

        # Sort by date and set as index
        fuel_data = fuel_data.sort_values("date").set_index("date")
        fuel_series = fuel_data["fuel_price"]

        print(f"  Loaded {len(fuel_series)} real fuel price entries from {fuel_path.name}")
        print(f"  Date range: {fuel_series.index.min().date()} to {fuel_series.index.max().date()}")
        print(f"  Price range: {fuel_series.min():.2f} to {fuel_series.max():.2f} GHS/litre")

        return fuel_series

    except Exception as e:
        print(f"  WARNING: Could not load fuel price file: {e}")
        return pd.Series(dtype=float)


def add_fallback_external_features(data: pd.DataFrame, base_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Create estimated (synthetic) external features when real data is missing.

    PLAIN ENGLISH: If your CSV file doesn't have columns for rainfall,
    temperature, fuel prices, etc., this function creates ROUGH ESTIMATES
    using seasonal formulas. For example, it knows that in Ghana:
      - The rainy season happens around March-June and September-October
      - Average temperature is about 27°C with small seasonal variation
      - Fuel prices tend to rise slowly over time
      - More supply usually means lower prices

    BUT FIRST: It checks for REAL data in these sources:
      1. If the data already has a "fuel_price" column, it uses it directly.
      2. If not, it looks for ghana_fuel_prices.csv in the project folder.
      3. Only if neither exists does it create the synthetic estimate.

    These estimates let the program run and produce SOME forecast today,
    but the results will NOT be accurate enough for real decisions until
    you replace them with real data (see guide above).
    """
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent

    data = data.copy()
    month = data["date"].dt.month

    # ---- RAINFALL ESTIMATE (Synthetic) -----------------------------------
    # PLAIN ENGLISH: This creates a fake rainfall number using a sine wave.
    # It assumes more rain in March-June and September-October (Ghana's two
    # rainy seasons). This is a VERY rough approximation.
    #
    # TO FIX: Get real daily rainfall data from Ghana Meteorological Agency
    # and add a column called "rainfall" to your CSV file.
    if "rainfall" not in data.columns:
        # Ghana has wetter months around the main rainy seasons; this encodes a
        # rough seasonal signal when measured rainfall is unavailable.
        data["rainfall"] = 75 + 55 * np.sin(2 * np.pi * (month - 3) / 12)

    # ---- TEMPERATURE ESTIMATE (Synthetic) --------------------------------
    # PLAIN ENGLISH: Creates a fake temperature. Ghana stays warm year-round
    # (about 27°C average) with slightly cooler temperatures in August and
    # warmer in February-March. This is a rough seasonal guess.
    #
    # TO FIX: Get real temperature data from Ghana Meteorological Agency
    # and add a column called "temperature".
    if "temperature" not in data.columns:
        data["temperature"] = 27 + 2.5 * np.cos(2 * np.pi * (month - 2) / 12)

    # ---- HUMIDITY ESTIMATE (Synthetic) -----------------------------------
    # PLAIN ENGLISH: Creates a fake humidity value. Ghana is generally humid
    # (70%+) with higher humidity during the rainy seasons.
    #
    # TO FIX: Get real humidity data from Ghana Meteorological Agency
    # and add a column called "humidity".
    if "humidity" not in data.columns:
        data["humidity"] = 70 + 12 * np.sin(2 * np.pi * (month - 4) / 12)

    # ---- EXCHANGE RATE ESTIMATE (Synthetic) ------------------------------
    # PLAIN ENGLISH: If the WFP data has both a price in local currency and a
    # USD price, we can calculate the exchange rate from the data itself.
    # Otherwise, this stays empty (NaN).
    #
    # TO FIX: Get the daily USD/GHS rate from the Bank of Ghana website
    # and add a column called "usd_ghs_rate".
    if "usd_ghs_rate" not in data.columns:
        if {"price", "usdprice"}.issubset(data.columns):
            usdprice = pd.to_numeric(data["usdprice"], errors="coerce")
            price = pd.to_numeric(data["price"], errors="coerce")
            data["usd_ghs_rate"] = (price / usdprice).replace([np.inf, -np.inf], np.nan)
        else:
            data["usd_ghs_rate"] = np.nan

    # ---- INFLATION RATE (From FAOSTAT data) ------------------------------
    # PLAIN ENGLISH: This one actually works with REAL data! The program
    # reads the faostat_cpi_ghana.csv file and calculates inflation from the
    # Consumer Price Index. The CPI data goes from 2000 to 2025.
    #
    # No fix needed — this is already working correctly.
    if "inflation_rate" not in data.columns:
        data["inflation_rate"] = np.nan
        cpi_path = Path(__file__).resolve().parent / "faostat_cpi_ghana.csv"
        if cpi_path.exists():
            cpi = pd.read_csv(cpi_path)
            if {"StartDate", "Value"}.issubset(cpi.columns):
                cpi["date"] = pd.to_datetime(cpi["StartDate"], errors="coerce")
                cpi = cpi[["date", "Value"]].dropna().sort_values("date")
                cpi["inflation_rate"] = cpi["Value"].pct_change(12) * 100
                cpi["year_month"] = cpi["date"].dt.to_period("M")
                inflation = cpi.groupby("year_month")["inflation_rate"].mean()
                data["year_month"] = data["date"].dt.to_period("M")
                data["inflation_rate"] = data["year_month"].map(inflation)
                data = data.drop(columns=["year_month"])

    # ---- FUEL PRICE (Real data from NPA if available, otherwise synthetic) -
    # PLAIN ENGLISH: This is the MOST IMPORTANT external feature. The model
    # prioritizes real data in this order:
    #   1. If the CSV already has a "fuel_price" column, use it directly.
    #   2. If not, check for ghana_fuel_prices.csv in the project folder.
    #   3. Only if neither exists, create a synthetic estimate.
    #
    # To provide real data: fill in the ghana_fuel_prices.csv template with
    # pump prices from the National Petroleum Authority (NPA) website:
    #   https://npa.gov.gh/ex-pump-prices/
    if "fuel_price" not in data.columns:
        # Step 1: Try to load from the ghana_fuel_prices.csv file
        fuel_series = load_fuel_prices(base_dir)
        if not fuel_series.empty:
            # Look up fuel price by date using index-based mapping.
            # fuel_series has a datetime index (date -> fuel_price).
            # pd.Series.map() with another Series performs index lookup.
            data = data.sort_values("date")
            data["fuel_price"] = data["date"].map(fuel_series)
            # Forward-fill between NPA updates (prices change every ~2 weeks)
            data["fuel_price"] = data["fuel_price"].ffill()
            # Back-fill for dates before the first NPA entry
            data["fuel_price"] = data["fuel_price"].bfill()

        # Step 2: If still no fuel_price data, fall back to synthetic estimate
        if "fuel_price" not in data.columns or data["fuel_price"].isna().all():
            if "fuel_price" in data.columns:
                data = data.drop(columns=["fuel_price"])
            # Fuel strongly affects transport costs from farm gates to Ghanaian
            # markets. Without measured fuel data, use an indexed trend proxy.
            ordered = data.sort_values("date")
            trend = np.linspace(100, 140, len(ordered))
            data.loc[ordered.index, "fuel_price"] = trend
            print("  Fuel price: Using SYNTHETIC estimate (linear trend)")
    else:
        print(f"  Fuel price: Using REAL data from main dataset")

    # ---- SUPPLY VOLUME ESTIMATE (Synthetic) ------------------------------
    # PLAIN ENGLISH: This creates a fake supply volume by assuming the price
    # tells us about supply. When the price is high, it assumes supply is low,
    # and vice versa. This is a very weak assumption (prices go up and down
    # for many other reasons too).
    #
    # Our results showed that supply_volume was the #2 predictor for Tomato
    # prices. Getting real supply data would dramatically improve forecasts.
    #
    # TO FIX: MoFA/SRID collects supply volume data from major markets across
    # Ghana. Request this data and add a column called "supply_volume" to CSV.
    if "supply_volume" not in data.columns:
        # Higher supply often lowers prices. Use inverse rolling price as a weak
        # proxy only when actual market supply volume is unavailable.
        rolling_price = data.sort_values("date")["price"].rolling(30, min_periods=1).mean()
        data.loc[data.sort_values("date").index, "supply_volume"] = 1 / rolling_price

    # Make sure all the external features are stored as numbers
    for col in EXTERNAL_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return data


def load_commodity_data(base_dir: Path, commodity: str) -> pd.DataFrame:
    """
    The main data loading pipeline.

    PLAIN ENGLISH: This function is the "front door" for all data processing.
    It runs these steps in order:
      1. Pick the best file (find_dataset)
      2. Read it and fix column names (normalize_columns)
      3. Identify what format it's in (detect_dataset_schema)
      4. Convert prices to Ghana Cedis (clean_price_to_ghana_cedis)
      5. Filter to only your commodity (e.g., just "Tomato" or "Maize")
      6. Remove extreme/weird prices (clip_extreme_prices)
      7. Fill in missing weather/economic data with estimates
         (add_fallback_external_features) — this is where synthetic data is added
      8. Average across all markets/regions to get ONE daily price per day
      9. Fill in any remaining gaps by smoothing across dates

    The result is a clean, daily spreadsheet that the models can learn from.
    """
    dataset_path = find_dataset(base_dir, commodity)
    print(f"Using dataset: {dataset_path.name}")

    data = pd.read_csv(dataset_path, low_memory=False)
    data = normalize_columns(data)
    schema_name = detect_dataset_schema(data, dataset_path.name)
    print(f"Detected dataset schema: {schema_name}")

    required = {"date", "commodity", "price"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce", dayfirst=True)
    data["commodity"] = data["commodity"].astype(str)
    data = clean_price_to_ghana_cedis(data)
    data = data.dropna(subset=["date", "commodity", "price_ghs"])

    exact = data["commodity"].str.casefold() == commodity.casefold()
    contains = data["commodity"].str.contains(commodity, case=False, na=False)
    filtered = data[exact].copy() if exact.any() else data[contains].copy()

    if filtered.empty:
        available = ", ".join(sorted(data["commodity"].dropna().unique())[:20])
        raise ValueError(
            f"No rows found for commodity '{commodity}'. Examples available: {available}"
        )

    selected_names = ", ".join(sorted(filtered["commodity"].unique())[:10])
    print(f"Selected commodity rows: {len(filtered):,} ({selected_names})")

    filtered = clip_extreme_prices(filtered)
    filtered["price"] = filtered["price_ghs"]
    filtered = add_fallback_external_features(filtered, base_dir=base_dir)

    # Aggregate to a daily commodity series. External factors are averaged across
    # markets/regions for the same date so Prophet receives one y value per ds.
    aggregation = {
        "price": "mean",
        "commodity": "count",
        **{col: "mean" for col in EXTERNAL_FEATURES},
    }
    daily = (
        filtered.groupby("date", as_index=False)
        .agg(aggregation)
        .sort_values("date")
        .rename(columns={"date": "ds", "price": "y", "commodity": "observation_count"})
    )

    daily = daily.set_index("ds").asfreq("D")
    daily["y"] = daily["y"].interpolate(method="time").ffill().bfill()
    daily["observation_count"] = daily["observation_count"].fillna(0)
    for col in EXTERNAL_FEATURES:
        daily[col] = daily[col].interpolate(method="time").ffill().bfill()

    print(
        "Cleaned daily series: "
        f"{len(daily):,} days from {daily.index.min().date()} to {daily.index.max().date()}"
    )
    return daily.reset_index()


# ============================================================================
#  STEP 2: FEATURE ENGINEERING
# ============================================================================
#
# This section creates the "engineered features" and "shock features" — new
# columns of data that help the model understand the market better.
#
# Think of it like this: The raw data just says "Tomato cost 20 GHS on July 15."
# This function adds context: "That's a 5% increase from yesterday, it's higher
# than the monthly average, and the market has been unusually jumpy lately."
# ============================================================================


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create calendar, lag, rolling, and shock features from price data.

    PLAIN ENGLISH: This function adds new columns that give the model a
    better understanding of the market. Here's what each group does:

    CALENDAR FEATURES (month, week, quarter)
    -----------------------------------------
    These tell the model what time of year it is. This matters because:
      - Tomato prices are very different in January vs July
      - Maize is cheap right after the harvest season
      - Demand goes up around Christmas and Ramadan

    LAG FEATURES (lag_1, lag_7, lag_14)
    ------------------------------------
    "Lag" means "go back in time."
      - lag_1  = the price yesterday
      - lag_7  = the price one week ago
      - lag_14 = the price two weeks ago
    These give the model a "memory" of recent prices.

    ROLLING MEAN FEATURES (rolling_mean_7, rolling_mean_30)
    --------------------------------------------------------
    These are SMOOTHED averages that filter out daily noise:
      - rolling_mean_7  = average price over the last week
      - rolling_mean_30 = average price over the last month
    Think of these as "trend lines."

    SHOCK FEATURES
    --------------
    These detect when something unusual is happening:
      - price_change_1d  = % change from yesterday
      - price_change_7d  = % change from last week
      - price_change_30d = % change from last month
      - volatility_7/30  = how erratically prices are moving
      - price_shock_score = is today's move unusually big?
      - price_shock_flag  = simple yes/no shock detector
      - rainfall_anomaly  = more/less rain than normal for this month
      - fuel_price_change = recent fuel cost movement
      - inflation_change  = recent inflation movement
      - fx_change         = recent cedi/dollar movement
      - external_shock_index = combined "how weird is everything?" score

    IMPORTANT: These features are based on PAST information only, so the
    model never "cheats" by knowing tomorrow's price.
    """
    data = data.copy().sort_values("ds")
    data["month"] = data["ds"].dt.month
    data["week"] = data["ds"].dt.isocalendar().week.astype(int)
    data["quarter"] = data["ds"].dt.quarter

    # Lag and rolling features let XGBoost learn short-term momentum, local
    # shocks, and market memory that Prophet's smooth trend may not fully catch.
    data["lag_1"] = data["y"].shift(1)
    data["lag_7"] = data["y"].shift(7)
    data["lag_14"] = data["y"].shift(14)
    data["rolling_mean_7"] = data["y"].shift(1).rolling(7, min_periods=1).mean()
    data["rolling_mean_30"] = data["y"].shift(1).rolling(30, min_periods=1).mean()

    # Shock features tell XGBoost when recent market behavior is unusual. They
    # are based on lagged information so the model is not allowed to peek at the
    # current target price while training or forecasting.
    lagged_price = data["y"].shift(1)
    data["price_change_1d"] = lagged_price.pct_change(1)
    data["price_change_7d"] = lagged_price.pct_change(7)
    data["price_change_30d"] = lagged_price.pct_change(30)
    data["volatility_7"] = data["price_change_1d"].rolling(7, min_periods=2).std()
    data["volatility_30"] = data["price_change_1d"].rolling(30, min_periods=2).std()

    rolling_return_mean = data["price_change_1d"].rolling(30, min_periods=7).mean()
    rolling_return_std = data["price_change_1d"].rolling(30, min_periods=7).std()
    data["price_shock_score"] = (
        (data["price_change_1d"] - rolling_return_mean) / rolling_return_std
    ).replace([np.inf, -np.inf], np.nan)
    data["price_shock_flag"] = data["price_shock_score"].abs().gt(2.5).astype(int)

    rainfall_monthly_mean = data.groupby("month")["rainfall"].transform("mean")
    data["rainfall_anomaly"] = data["rainfall"] - rainfall_monthly_mean
    data["fuel_price_change"] = data["fuel_price"].pct_change(7)
    data["inflation_change"] = data["inflation_rate"].diff(30)
    data["fx_change"] = data["usd_ghs_rate"].pct_change(7)
    data["external_shock_index"] = (
        data[["rainfall_anomaly", "fuel_price_change", "inflation_change", "fx_change"]]
        .abs()
        .rank(pct=True)
        .mean(axis=1)
    )

    return data


def fill_missing_features(data: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """
    Fill any gaps in the feature columns.

    PLAIN ENGLISH: Sometimes there are holes in the data (like missing
    temperature readings for a few days). This function fills those gaps by:
      1. Carrying forward the last known value (ffill)
      2. Carrying backward the next known value (bfill)
      3. If still missing, using the median (middle) value
      4. If still missing, setting it to 0

    This is better than deleting those days, because we keep the price data
    even if one of the explanatory factors has a small gap.
    """
    data = data.copy()
    for col in columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].ffill().bfill()
        if data[col].isna().any():
            median = data[col].dropna().median()
            if pd.notna(median):
                data[col] = data[col].fillna(median)
        if data[col].isna().any():
            data[col] = data[col].fillna(0)
    return data


# ============================================================================
#  STEP 3: TRAINING THE MODELS (The "Two Teachers" Approach)
# ============================================================================
#
# This is the heart of the system. We use TWO models that work together:
#
#  MODEL 1: Prophet (The "Big Picture" Teacher)
#  ----------------------------------------------
#  Prophet is great at seeing the big patterns:
#    - LONG-TERM TREND: Are prices generally rising or falling over years?
#    - SEASONALITY: When are prices high or low during the year?
#    - WEEKLY PATTERNS: Do prices change depending on the day of the week?
#    - CHANGEPOINTS: Did something suddenly change (policy, shock)?
#
#  MODEL 2: XGBoost (The "Detail" Teacher)
#  ----------------------------------------
#  XGBoost is great at finding COMPLEX PATTERNS in many different factors.
#  It tries to predict the MISTAKES that Prophet made — this is called
#  "residual learning" or "error correction."
#
#  HOW THEY WORK TOGETHER:
#    1. Prophet makes its best guess based on time patterns alone.
#    2. We compare Prophet's guess to the actual price (calculate the ERROR).
#    3. XGBoost learns to PREDICT THAT ERROR using weather, fuel, supply, etc.
#    4. The final forecast = Prophet's guess + XGBoost's correction.
#
#  WHY THIS WORKS: Prophet handles the smooth, predictable parts (seasons,
#  trends). XGBoost handles the sharp corrections (a sudden rainstorm, a fuel
#  price hike, a supply glut). Together they outperform either model alone.
# ============================================================================


def train_prophet(prophet_data: pd.DataFrame) -> Prophet:
    """
    Train Prophet Model — the "big picture" forecaster.

    PLAIN ENGLISH: Prophet looks at the price history and figures out:
      - The overall trend (e.g., "maize prices have been going up 5% per year")
      - The seasonal pattern (e.g., "prices always drop in August after harvest")
      - The weekly pattern (e.g., "prices are highest on market days")
      - Changepoints (e.g., "something changed in 2020 — prices started rising faster")

    Prophet is from Facebook/Meta and is designed specifically for business
    forecasting. It's very good at handling missing data and outliers.
    """
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
    )
    model.fit(prophet_data[["ds", "y"]])
    return model


def train_xgboost_residual_model(data: pd.DataFrame) -> xgb.XGBRegressor:
    """
    Train XGBoost to correct Prophet's mistakes.

    PLAIN ENGLISH: After Prophet makes its prediction, we calculate the
    DIFFERENCE between Prophet's guess and the actual price. That difference
    is called the "residual" or "error."

    XGBoost's job is to predict this error based on all the other information:
    weather, fuel prices, supply, etc. If XGBoost can predict WHEN and WHY
    Prophet was wrong, we can add that correction back in.

    For example, if Prophet tends to overestimate prices when it's raining
    heavily (because people can't get to market, reducing supply), XGBoost
    will learn: "When rainfall is very high, Prophet's prediction is too high,
    so subtract this amount to correct it."

    XGBoost settings (n_estimators=300, max_depth=4, etc.) control how
    complex the model can be. These work well for agricultural data.
    """
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    model.fit(data[FEATURE_COLUMNS], data["residual"])
    return model


def fit_hybrid_model(data: pd.DataFrame) -> Tuple[Prophet, xgb.XGBRegressor, pd.DataFrame]:
    """
    Fit both models together and return training predictions.

    PLAIN ENGLISH: This is where we:
      1. Train Prophet on the price data.
      2. Use Prophet to predict all the historical prices.
      3. Calculate Prophet's errors (actual - predicted).
      4. Create the engineered features (lags, shocks, etc.).
      5. Train XGBoost to predict those errors.
      6. Combine Prophet + XGBoost for the final "hybrid" prediction.
      7. Return all three: the Prophet model, the XGBoost model, and the
         data with all the predictions added.
    """
    prophet_model = train_prophet(data)
    prophet_predictions = prophet_model.predict(data[["ds"]])

    model_data = data.copy()
    model_data["prophet_prediction"] = prophet_predictions["yhat"].to_numpy()
    model_data["residual"] = model_data["y"] - model_data["prophet_prediction"]
    model_data = add_engineered_features(model_data)
    model_data = fill_missing_features(model_data, FEATURE_COLUMNS)

    xgb_model = train_xgboost_residual_model(model_data)
    model_data["residual_prediction"] = xgb_model.predict(model_data[FEATURE_COLUMNS])
    model_data["final_prediction"] = (
        model_data["prophet_prediction"] + model_data["residual_prediction"]
    )

    return prophet_model, xgb_model, model_data


# ============================================================================
#  STEP 4: EVALUATION (How accurate is the model?)
# ============================================================================
#
# To know if the model is any good, we test it on data it has NEVER seen
# before. This is called "temporal holdout" — we hide the most recent days
# from the model, let it forecast those days, then compare its forecast to
# what actually happened.
#
# We use four measurements:
#   MAE  (Mean Absolute Error):  On average, how many Cedis was the forecast off by?
#   RMSE (Root Mean Squared Error): Like MAE but punishes BIG mistakes more.
#   MAPE (Mean Absolute Percentage Error): What % was the forecast off by?
#   R²   (R-squared): How much of the price movement does the model explain?
#                      1.0 = perfect, 0.0 = useless, negative = worse than guessing
# ============================================================================


def evaluate_temporal_holdout(data: pd.DataFrame, test_days: int = 30) -> Dict[str, float]:
    """
    Test the model on the most recent days (which it hasn't seen yet).

    PLAIN ENGLISH: Imagine it's 30 days ago. We give the model all the data
    from BEFORE that point, but NOT the last 30 days. Then we ask it to
    forecast those 30 days. Finally, we compare its forecast to what really
    happened.

    This is the HONEST test — it tells you how the model would have performed
    if you had used it in real life 30 days ago. The holdout score matters
    much more than the training score.
    """
    if len(data) <= test_days + 45:
        return {}

    train = data.iloc[:-test_days].copy()
    test = data.iloc[-test_days:].copy()

    prophet_model, xgb_model, train_model_data = fit_hybrid_model(train)
    prophet_test = prophet_model.predict(test[["ds"]])

    test_features = build_future_features(train_model_data, test[["ds"]])
    test_prediction = prophet_test["yhat"].to_numpy() + xgb_model.predict(
        test_features[FEATURE_COLUMNS]
    )

    return evaluate_predictions(test["y"], pd.Series(test_prediction, index=test.index))


def evaluate_predictions(actual: pd.Series, prediction: pd.Series) -> Dict[str, float]:
    """
    Calculate accuracy measurements.

    PLAIN ENGLISH: This compares the forecasted prices to the actual prices
    and calculates four numbers:

    MAE (Mean Absolute Error):        "On average, the forecast was off by X Cedis."
    RMSE (Root Mean Squared Error):   Similar, but big mistakes count extra.
    MAPE (Mean Absolute % Error):     "On average, the forecast was off by X%."
    R² (R-squared):                   "The model explains X% of price movements."

    For example:
      MAPE = 5%  → The forecast is typically within 5% of the real price.
      MAPE = 25% → The forecast is typically off by one-quarter — not great.
      R² = 0.95  → The model explains 95% of price movements (very good).
      R² < 0     → The model is worse than just guessing the average price.
    """
    mae = mean_absolute_error(actual, prediction)
    rmse = float(np.sqrt(mean_squared_error(actual, prediction)))
    non_zero_actual = actual.replace(0, np.nan)
    mape = float((np.abs((actual - prediction) / non_zero_actual)).mean() * 100)
    r2 = r2_score(actual, prediction)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def print_metrics(metrics: Dict[str, float], title: str = "Model accuracy") -> None:
    """
    Print the accuracy measurements in a readable format.

    PLAIN ENGLISH: This just displays the numbers nicely so you can read
    them. If there aren't enough observations to test on, it says so.
    """
    print(f"\n{title}")
    if not metrics:
        print("Not enough observations for this validation window.")
        return
    for metric, value in metrics.items():
        suffix = "%" if metric == "MAPE" else ""
        print(f"{metric}: {value:.4f}{suffix}")


# ============================================================================
#  STEP 5: PREDICTING THE FUTURE
# ============================================================================
#
# Once the models are trained, we need to create features for dates in the
# future. This is tricky because we don't know what the weather, fuel prices,
# or supply will be 30 days from now.
#
# CURRENT APPROACH (Conservative):
#   - Calendar features: easy (we know what month/quarter it will be)
#   - Weather features: use the latest known values (assume no change)
#   - Economic features: use the latest known values
#   - Lag features: use the latest prices
#
# BETTER APPROACH (For the future):
#   - Forecast fuel prices forward using a simple trend model
#   - Use seasonal averages for weather instead of latest known values
#   - Use weather forecasts from Ghana Meteorological Agency
# ============================================================================


def build_future_features(history: pd.DataFrame, future_dates: pd.DataFrame) -> pd.DataFrame:
    """
    Create features for future dates (for making predictions).

    PLAIN ENGLISH: To forecast tomorrow's price, the model needs tomorrow's
    weather, fuel price, etc. — but we don't know those yet! So we use the
    LATEST KNOWN values as our best guess.

    For example, if today's fuel price is 120 GHS per litre, we assume it
    will stay 120 GHS for the whole forecast period. This is conservative
    but not ideal.

    The lags (lag_1, etc.) use the most recent prices. This means the
    forecast will naturally decay toward the recent average the further
    out we go.
    """
    future = future_dates.copy()
    future["month"] = future["ds"].dt.month
    future["week"] = future["ds"].dt.isocalendar().week.astype(int)
    future["quarter"] = future["ds"].dt.quarter

    latest_external = history.sort_values("ds").iloc[-1][EXTERNAL_FEATURES]
    for col in EXTERNAL_FEATURES:
        future[col] = latest_external[col]

    # For future lags, use the latest observed prices. This is intentionally
    # conservative; in production you can update lags iteratively with each new
    # hybrid forecast if you want multi-step feedback.
    prices = history.sort_values("ds")["y"]
    future["lag_1"] = prices.iloc[-1]
    future["lag_7"] = prices.iloc[-7:].mean() if len(prices) >= 7 else prices.mean()
    future["lag_14"] = prices.iloc[-14:].mean() if len(prices) >= 14 else prices.mean()
    future["rolling_mean_7"] = prices.iloc[-7:].mean() if len(prices) >= 7 else prices.mean()
    future["rolling_mean_30"] = prices.iloc[-30:].mean() if len(prices) >= 30 else prices.mean()

    latest_shocks = history.sort_values("ds").iloc[-1][SHOCK_FEATURES]
    for col in SHOCK_FEATURES:
        future[col] = latest_shocks[col]

    return fill_missing_features(future, FEATURE_COLUMNS)


# ============================================================================
#  STEP 6: FEATURE IMPORTANCE (What drives prices?)
# ============================================================================
#
# One of the most useful outputs of the model is "feature importance" — it
# tells you WHICH factors matter most for predicting prices. This helps you
# understand the market better and decide what data to collect.
#
# XGBoost measures importance in THREE ways:
#
#   WEIGHT (Split frequency):
#   "How often does the model use this feature to make decisions?"
#   This tells you which features are most active. A high weight means the
#   model keeps coming back to this feature.
#
#   GAIN (Quality of splits):
#   "When this feature is used, how much does it improve the prediction?"
#   This tells you which features have the STRONGEST predictive power.
#   A feature with high gain is like a highly accurate measuring tool.
#
#   COVER (Number of observations):
#   "How many data points does this feature affect?"
#   This tells you which features influence the broadest range of prices.
# ============================================================================


def plot_feature_importance(
    model: xgb.XGBRegressor,
    output_path: Path,
    max_features: int = 15,
) -> None:
    """
    Plot XGBoost feature importance (weight, gain, cover) and print top features.

    PLAIN ENGLISH: This creates a bar chart showing which factors are most
    important for predicting prices. You'll see three charts side by side:

    LEFT CHART — Weight (Most Active Features):
      Which features does the model use the most often?
      Example for Maize: fuel_price was used 558 times, rainfall 515 times.

    MIDDLE CHART — Gain (Strongest Predictors):
      Which features give the best predictions when they're used?
      Example for Maize: fuel_price had a gain of 4,604 — meaning it was
      extremely powerful at splitting good predictions from bad ones.

    RIGHT CHART — Cover (Broadest Impact):
      Which features affect the most price observations?

    Parameters
    ----------
    model : Trained XGBRegressor.
    output_path : Path to save the importance plot PNG.
    max_features : Number of top features to show per importance type.
    """
    booster = model.get_booster()
    importance_types = ["weight", "gain", "cover"]
    titles = {
        "weight": "Weight\n(split count)",
        "gain": "Gain\n(average improvement)",
        "cover": "Cover\n(average observation count)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(20, max_features * 0.55 + 1.5))

    for ax, imp_type in zip(axes, importance_types):
        score_dict = booster.get_score(importance_type=imp_type)
        if not score_dict:
            ax.text(0.5, 0.5, "No importance data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(titles[imp_type])
            continue

        items = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)[:max_features]
        features, scores = zip(*items)
        ax.barh(range(len(features)), scores, color="steelblue", edgecolor="white")
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.set_title(titles[imp_type])
        ax.invert_yaxis()

        # Annotate each bar with its score
        for i, (_, v) in enumerate(items):
            ax.text(v + max(scores) * 0.01, i, f"{v:.0f}", va="center", fontsize=8)

    fig.suptitle("XGBoost Feature Importance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    print(f"\nSaved feature importance plot: {output_path}")

    if "agg" not in plt.get_backend().lower():
        plt.show()
    else:
        plt.close(fig)

    # Also print the top features to the console
    print("\n--- Top features by Gain (quality of splits) ---")
    gain_scores = booster.get_score(importance_type="gain")
    if gain_scores:
        for f, s in sorted(gain_scores.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {f}: {s:.2f}")

    print("\n--- Top features by Weight (split frequency) ---")
    weight_scores = booster.get_score(importance_type="weight")
    if weight_scores:
        for f, s in sorted(weight_scores.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {f}: {s:.0f}")


# ============================================================================
#  OUTPUT: RECOMMENDATION AND PLOTTING
# ============================================================================


def make_recommendation(history: pd.DataFrame, forecast: pd.DataFrame) -> None:
    """
    Print a market recommendation based on the expected price change.

    PLAIN ENGLISH: This tells you what to do with your produce:
      - If prices are expected to RISE more than 10%: "HOLD your produce —
        wait for higher prices."
      - If prices are expected to FALL more than 10%: "SELL your produce
        now — prices will drop."
      - If prices are stable (between -10% and +10%): "MARKET STABLE —
        no urgent action needed."

    IMPORTANT: The 10% threshold is a starting recommendation. For real use,
    this should be adjusted based on:
      - Storage costs (how much does it cost to hold the produce?)
      - Spoilage rates (tomatoes spoil faster than maize)
      - Your personal risk tolerance
    """
    current_price = float(history.sort_values("ds")["y"].iloc[-1])
    future_price = float(forecast["final_forecast"].iloc[-1])
    percent_change = ((future_price - current_price) / current_price) * 100

    print(f"\nExpected price change: {percent_change:.2f}%")
    if percent_change > 10:
        print("Recommendation: Hold produce for higher future prices.")
    elif percent_change < -10:
        print("Recommendation: Sell produce soon.")
    else:
        print("Recommendation: Market stable.")


def plot_forecast(
    history: pd.DataFrame,
    future_forecast: pd.DataFrame,
    commodity: str = DEFAULT_COMMODITY,
    output_path: Optional[Path] = None,
) -> None:
    """
    Plot actual prices, Prophet forecast, and hybrid forecast on one chart.

    PLAIN ENGLISH: This creates a visual chart with four lines:
      1. Actual Prices (solid line) — what prices really were
      2. Prophet Forecast (dashed line) — what Prophet predicted
      3. Hybrid Forecast (thick line) — Prophet + XGBoost combined
      4. Future Forecast (thick line) — what we predict for the next N days

    The chart is saved as an image file (PNG) so you can share it with
    colleagues or include it in reports.
    """
    if output_path is None:
        output_path = Path("hybrid_forecast_plot.png")

    plt.figure(figsize=(13, 7))
    plt.plot(history["ds"], history["y"], label="Actual Prices", linewidth=2)
    plt.plot(
        history["ds"],
        history["prophet_prediction"],
        label="Prophet Forecast",
        linestyle="--",
    )
    plt.plot(
        history["ds"],
        history["final_prediction"],
        label="Hybrid Forecast",
        linewidth=2,
    )
    plt.plot(
        future_forecast["ds"],
        future_forecast["final_forecast"],
        label=f"Next {len(future_forecast)} Days Hybrid Forecast",
        linewidth=2,
    )
    plt.title(f"Ghana Agricultural Commodity Price Forecast: {commodity}")
    plt.xlabel("Date")
    plt.ylabel("Price (GHS)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150)
    print(f"\nSaved forecast plot: {output_path}")

    if "agg" not in plt.get_backend().lower():
        plt.show()
    else:
        plt.close()


# ============================================================================
#  REUSING SAVED MODELS
# ============================================================================
#
# Training the models takes some time. Once trained, they are saved to disk
# as .pkl files (prophet_model.pkl and xgb_model.pkl). You can load these
# saved models later to make new forecasts WITHOUT retraining — this is much
# faster.
#
# To use saved models:
#   python agri_price_model.py --commodity Maize --from-saved
#
# This loads the previously trained models and runs them on the latest data.
# ============================================================================


def load_saved_models(base_dir: Path) -> Tuple[Prophet, xgb.XGBRegressor]:
    """
    Load previously saved Prophet and XGBoost model files.

    PLAIN ENGLISH: After you've trained the models once, they're saved as
    files on your computer. This function reads them back into memory so you
    can make new forecasts without waiting for retraining.

    If the files don't exist yet (you haven't trained the models), it gives
    you an error message telling you to run the script without --from-saved
    first.
    """
    prophet_path = base_dir / "prophet_model.pkl"
    xgb_path = base_dir / "xgb_model.pkl"

    if not prophet_path.exists():
        raise FileNotFoundError(
            f"{prophet_path} not found. Train models first by running without --from-saved."
        )
    if not xgb_path.exists():
        raise FileNotFoundError(
            f"{xgb_path} not found. Train models first by running without --from-saved."
        )

    prophet_model: Prophet = joblib.load(prophet_path)
    xgb_model: xgb.XGBRegressor = joblib.load(xgb_path)
    print(f"Loaded {prophet_path.name} and {xgb_path.name}")
    return prophet_model, xgb_model


def predict_from_loaded(
    commodity: str,
    forecast_days: int = 30,
    base_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load saved models and generate a forecast for a given commodity.

    PLAIN ENGLISH: This is a complete "quick forecast" function that:
      1. Loads the latest price data for your commodity
      2. Loads the previously trained Prophet + XGBoost models
      3. Creates all the features (engineering + shocks)
      4. Runs both models to produce a forecast
      5. Prints the forecast table
      6. Returns both the historical data and the forecast

    Parameters
    ----------
    commodity : Commodity name (flexible matching).
    forecast_days : Number of days to forecast.
    base_dir : Directory containing the saved models and data files.

    Returns
    -------
    Tuple of (history DataFrame, forecast DataFrame).
    """
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent

    # Load and prepare historical data
    data = load_commodity_data(base_dir, commodity)

    if len(data) < 45:
        raise ValueError("At least 45 daily observations are needed for a meaningful forecast.")

    # Load saved models
    prophet_model, xgb_model = load_saved_models(base_dir)

    # Build full feature set for the history so we can build future features
    engine_data = add_engineered_features(data.copy())
    engine_data = fill_missing_features(engine_data, FEATURE_COLUMNS)

    # Prophet future dates
    future = prophet_model.make_future_dataframe(periods=forecast_days, freq="D")
    prophet_future = prophet_model.predict(future)
    future_dates = prophet_future.tail(forecast_days)[["ds"]]

    # XGBoost residual prediction
    future_features = build_future_features(engine_data, future_dates)
    residuals = xgb_model.predict(future_features[FEATURE_COLUMNS])

    forecast = future_dates.copy()
    forecast["prophet_forecast"] = prophet_future.tail(forecast_days)["yhat"].values
    forecast["final_forecast"] = forecast["prophet_forecast"] + residuals

    print(f"\nNext {forecast_days}-day forecast for {commodity}")
    print(forecast[["ds", "prophet_forecast", "final_forecast"]].to_string(index=False))

    return data, forecast


# ============================================================================
#  MAIN PIPELINE (Putting it all together)
# ============================================================================
#
# This is the main program that runs when you execute:
#     python agri_price_model.py
#
# It runs through the ENTIRE workflow step by step:
#
#  STEP 1: Load and clean the data
#  STEP 2: Test the model on unseen recent data (honest evaluation)
#  STEP 3: Train both models on ALL the data
#  STEP 4: Report training accuracy (for diagnostic purposes)
#  STEP 5: Show what factors drive prices (feature importance)
#  STEP 6: Forecast the next N days
#  STEP 7: Save the trained models for reuse
#  STEP 8: Make a recommendation (hold, sell, or stable)
#  STEP 9: Create and save the forecast chart
# ============================================================================


def main() -> None:
    """Run the complete Prophet + XGBoost hybrid forecasting workflow."""
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    commodity = args.commodity
    forecast_days = args.forecast_days
    test_days = args.test_days

    # ----- Mode 1: Load saved models and predict ---------------------------
    if args.from_saved:
        data, forecast = predict_from_loaded(commodity, forecast_days, base_dir)
        make_recommendation(data, forecast)
        if not args.no_plot:
            output_plot = output_dir / "hybrid_forecast_plot.png"
            plot_forecast(
                data.assign(prophet_prediction=np.nan, final_prediction=np.nan),
                forecast,
                commodity=commodity,
                output_path=output_plot,
            )
        return

    # ----- Mode 2: Train from scratch --------------------------------------
    print(f"\n{'='*60}")
    print(f"  Commodity: {commodity}")
    print(f"  Forecast horizon: {forecast_days} days")
    print(f"{'='*60}\n")

    data = load_commodity_data(base_dir, commodity)

    if len(data) < 45:
        raise ValueError("At least 45 daily observations are recommended for this model.")

    # Step 1: Evaluate on the most recent unseen days before fitting on all data.
    holdout_metrics = evaluate_temporal_holdout(data, test_days=test_days)
    print_metrics(holdout_metrics, f"{test_days}-day temporal holdout accuracy")

    if args.eval_only:
        print("\n--eval-only specified. Skipping full retraining and model saving.")
        return

    # Step 2: Train Prophet and XGBoost on all available cleaned data.
    prophet_model, xgb_model, model_data = fit_hybrid_model(data)

    # Step 3: Report full-fit accuracy as a training diagnostic.
    full_fit_metrics = evaluate_predictions(model_data["y"], model_data["final_prediction"])
    print_metrics(full_fit_metrics, "Full-data fit accuracy diagnostic")

    # Step 4: Show XGBoost feature importance if requested.
    if args.show_importance:
        importance_path = output_dir / "feature_importance.png"
        plot_feature_importance(xgb_model, output_path=importance_path)

    # Step 5: Forecast the next N days using Prophet and XGBoost correction.
    future = prophet_model.make_future_dataframe(periods=forecast_days, freq="D")
    prophet_future = prophet_model.predict(future)
    future_n = prophet_future.tail(forecast_days)[["ds", "yhat"]].rename(
        columns={"yhat": "prophet_forecast"}
    )
    future_features = build_future_features(model_data, future_n[["ds"]])
    future_n["predicted_residual"] = xgb_model.predict(future_features[FEATURE_COLUMNS])
    future_n["final_forecast"] = (
        future_n["prophet_forecast"] + future_n["predicted_residual"]
    )

    print(f"\nNext {forecast_days}-day forecast")
    print(future_n[["ds", "prophet_forecast", "final_forecast"]].to_string(index=False))

    # Step 6: Save trained models for reuse.
    prophet_path = output_dir / "prophet_model.pkl"
    xgb_path = output_dir / "xgb_model.pkl"
    joblib.dump(prophet_model, prophet_path)
    joblib.dump(xgb_model, xgb_path)
    print(f"\nSaved {prophet_path.name} and {xgb_path.name}")

    # Step 7: Generate market recommendation and plot results.
    make_recommendation(model_data, future_n)

    if not args.no_plot:
        output_plot = output_dir / "hybrid_forecast_plot.png"
        plot_forecast(model_data, future_n, commodity=commodity, output_path=output_plot)


if __name__ == "__main__":
    main()
