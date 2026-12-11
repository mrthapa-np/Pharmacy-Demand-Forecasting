# Predicting Medicine Demand in Nepalese Community Pharmacies Using Machine Learning and Environmental Covariates

MSc Data Science and Computational Intelligence, Softwarica College of IT and E-Commerce in collaboration with Coventry University.
Module STW7048CEM Computing Individual Research Project. Bibek Thapa, 2026.

This repository holds the code and data for my MSc project. I compare statistical models, machine learning models (Random Forest and XGBoost) and models for rare-selling medicines on weekly medicine sales. I also test whether weekly disease counts and weather make the forecasts better.

## Data

| File | What it is |
|---|---|
| `ewars_weekly_2024_2025.csv` | Weekly EWARS disease counts for 2024 and 2025, read from the EDCD weekly bulletins and checked against them |
| `ewars_corrections_log.csv` | Every correction made to the EWARS series |
| `weather_kathmandu_2024_2025.csv` | Daily weather for Kathmandu (minimum and maximum temperature, rainfall and humidity) |
| `open-meteo-27.73N85.35E1335m.csv` | The original ERA5 weather file downloaded from Open-Meteo |
| `pharmacy_sales_2024_2025.csv` | Simulated daily sales for four pharmacies and 12 medicines |
| `oracle_expected_weekly_C_D.csv` | True expected demand for Pharmacies C and D, used for the noise floor |
| `product_mapping.csv` | Product names matched to generic names and ATC codes |

The disease counts and the weather are real. The pharmacy sales are simulated, because dated sales records could not be obtained. Their weekly levels were set from a real pharmacy's averages. The real pharmacy files are confidential and are not included here.

Sources: EWARS weekly bulletins from the Epidemiology and Disease Control Division (edcd.gov.np). Weather from the Open-Meteo historical weather API (open-meteo.com), ERA5 reanalysis for 27.73 N, 85.35 E.

## Code

| File | What it does |
|---|---|
| `Pharmacy_Demand_Forecasting_Clean_Bibek_Thapa.ipynb` | The full project in one Google Colab notebook |
| `01_build_dataset.py` | Builds the weekly data, fills gaps and sorts the series into regular and rare-selling |
| `02_forecast.py` | Runs every model, one week ahead with an expanding window |
| `03_evaluate.py` | Scores, significance tests, plots and the reorder signal |
| `04_eda_recovery.py` | Data plots and the check of the effects built into the simulation |
| `05_oracle_noise_floor.py` | Best possible score for Pharmacies C and D |
| `06_multiseed.py` | Repeats the main models on five new simulated data sets |
| `make_sales.py` | Makes the simulated sales file again from seed 2026 |
| `extract_ewars_v2.py` | Reads the weekly counts from the EDCD bulletin PDFs |

## How to run

In Google Colab: open the notebook, choose Runtime > Run all and upload the data files when asked. Parts 1 to 5 take about 15 to 25 minutes and Part 6 another 20 to 40 minutes.

On a computer:

```
pip install -r requirements.txt
python 01_build_dataset.py --data . --out pipeline_output
python 02_forecast.py --master pipeline_output/weekly_master_dataset.csv --adi pipeline_output/adi_cv2_classification.csv --out results
python 03_evaluate.py --results results --master pipeline_output/weekly_master_dataset.csv --adi pipeline_output/adi_cv2_classification.csv
python 04_eda_recovery.py --data . --master pipeline_output/weekly_master_dataset.csv --adi pipeline_output/adi_cv2_classification.csv --out results
python 05_oracle_noise_floor.py --results results --oracle oracle_expected_weekly_C_D.csv
python 06_multiseed.py --data . --seeds 101,202,303,404,505 --out results/multiseed --params results/optuna_best_params.json
```

## Results

Running the notebook or the scripts makes all the tables and figures used in the report. Random Forest on past sales (MASE 0.951), ARIMA (0.961) and ARIMAX (0.963) did best, and all three beat the naive forecast (1.138). Adding disease and weather data did not improve the machine learning models. For rare-selling medicines SBA (1.158) and Croston did best.
