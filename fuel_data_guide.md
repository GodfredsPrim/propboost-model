# Adding Real Fuel Price Data to the Ghana Agri-Price Model

## Why This Matters

Our model's feature importance analysis showed that **fuel_price is the #1 predictor**
for Maize prices in Ghana. However, the model currently uses a **synthetic estimate**
(a simple upward trend from 100 to 140) because we don't have real data yet.

**Replacing this estimate with real NPA fuel price data is the single most impactful
improvement you can make to the model's accuracy.**

## Step-by-Step Guide

### Step 1: Visit the NPA Website

Go to the National Petroleum Authority's official ex-pump prices page:

> **https://npa.gov.gh/ex-pump-prices/**

The NPA publishes official pricing bulletins every two weeks (bi-weekly) with the
latest petrol (gasoline) and diesel pump prices.

### Step 2: Download Historical Bulletins

- Download as many historical bulletins as you can find (ask NPA for archives)
- Each bulletin shows:
  - **Effective date** — when the new price takes effect
  - **Petrol (Gasoline) price** — in GHS per litre
  - **Diesel (AGO) price** — in GHS per litre
  - **LPG price** — in GHS per kg

### Step 3: Extract the Petrol Price

From each bulletin, note down:
- **Date**: The effective date (usually a Monday, e.g., 16/01/2023)
- **Petrol price**: The pump price in GHS per litre (e.g., 12.00)

### Step 4: Fill in the Template

The project has a template file: **`ghana_fuel_prices.csv`**

Open this file in Excel or a text editor. The format is:

```
date,fuel_price
01/01/2023,12.00
15/01/2023,12.25
01/02/2023,12.50
```

- **date**: Use DD/MM/YYYY format
- **fuel_price**: Petrol pump price in GHS per litre
- Include every historical data point you can find
- More data = better model accuracy!

### Step 5: Run the Model

Once the `ghana_fuel_prices.csv` file is filled in, run the model normally:

```
python agri_price_model.py --commodity Maize --show-importance
```

The model will automatically:
1. Detect the `ghana_fuel_prices.csv` file
2. Read the real fuel prices
3. Forward-fill between NPA updates (since prices change every 2 weeks)
4. Use real data instead of the synthetic estimate

You should see this message when it works:
```
  Loaded X real fuel price entries from ghana_fuel_prices.csv
  Date range: YYYY-MM-DD to YYYY-MM-DD
  Price range: X.XX to X.XX GHS/litre
  Fuel price: Using REAL data
```

### Step 6: Compare Results

Run the model with and without the fuel price data to see the improvement:

**Before (synthetic fuel_price):**
```
python agri_price_model.py --commodity Maize --eval-only
```

**Rename the fuel file temporarily:**
```
move ghana_fuel_prices.csv ghana_fuel_prices.csv.backup
```

**Run without real data:**
```
python agri_price_model.py --commodity Maize --eval-only
```

**Restore the file:**
```
move ghana_fuel_prices.csv.backup ghana_fuel_prices.csv
```

**After (real fuel_price):**
```
python agri_price_model.py --commodity Maize --eval-only
```

Compare the MAPE (Mean Absolute Percentage Error) — it should improve with real data.

## Historical Reference Prices (Approximate)

If you can't find all historical data, here are approximate yearly averages
to help you validate your data:

| Year | Petrol Price (GHS/litre) | Notes |
|------|------------------------|-------|
| 2015 | ~3.50 | Relatively stable |
| 2016 | ~3.80 | Gradual increase |
| 2017 | ~4.20 | Stable period |
| 2018 | ~4.50 | Moderate rise |
| 2019 | ~4.80 | Pre-COVID levels |
| 2020 | ~4.20 | COVID-era drop |
| 2021 | ~5.00 | Recovery |
| 2022 | ~6.50 | Sharp increase |
| 2023 | ~12.00 | Deregulation impact |
| 2024 | ~14.50 | Continued rise |
| 2025 | ~16.00 | Current levels |

## Next Steps After Adding Fuel Price Data

Once you have real fuel price data, the next best improvements are:

1. **Supply volume data** — from MoFA/SRID (was #2 for Tomato)
2. **Real weather data** — from Ghana Meteorological Agency
3. **Daily USD/GHS exchange rates** — from Bank of Ghana
4. **Region-specific models** — train separate models for different regions

## Need Help?

If the NPA website doesn't have the historical data you need, try these
alternative sources:

- **GlobalPetrolPrices.com** — has Ghana gasoline price history (in USD)
- **Bank of Ghana** — economic data portal
- **MoFA/SRID** — Ministry of Food and Agriculture statistics
