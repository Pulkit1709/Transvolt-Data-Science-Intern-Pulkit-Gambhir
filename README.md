# Demand Forecasting Case Study

This project forecasts daily demand for three SKUs across three supermarkets using a leakage-safe, production-style time-series workflow.

## Structure

- `data/`: raw input CSVs copied from the provided source files.
- `src/forecasting_case_study.py`: end-to-end reproducible pipeline.
- `notebooks/Demand_Forecasting_Case_Study.ipynb`: documented notebook interface.
- `outputs/`: forecast, model comparison, evaluation, feature importance, data-quality tables, and figures.
- `reports/Executive_Summary.pdf`: executive PDF summary.
- `presentation/Demand_Forecasting_Case_Study.pptx`: consulting-style PowerPoint.
- `models/`: serialized best model when the selected model is ML-based.

## How to Reproduce

```bash
C:\Users\Lenovo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe src\forecasting_case_study.py
```

## Methodology

The validation strategy uses expanding-window walk-forward backtests. Each fold trains only on historical data and forecasts exactly 56 days ahead. ML forecasts are generated recursively so lag and rolling features use actual history before the forecast origin and model predictions inside the forecast horizon.

Primary metric: WAPE, because it translates directly into total unit planning error and is easier for supply-chain teams to act on than squared-error metrics.

Best model: `Seasonal Naive`.

## Key Output

The model comparison table ranks models by WAPE:

| model | MAE | RMSE | MAPE | sMAPE | WAPE | R2 |
| --- | --- | --- | --- | --- | --- | --- |
| Seasonal Naive | 4.40 | 28.12 | 4.66 | 3.85 | 5.71 | 0.33 |
| Moving Average | 4.67 | 28.14 | 5.15 | 4.32 | 6.06 | 0.33 |
| SARIMA | 4.79 | 28.18 | 5.31 | 4.49 | 6.23 | 0.32 |
| Naive | 4.82 | 28.06 | 5.36 | 4.49 | 6.26 | 0.33 |
| Linear Regression | 6.74 | 28.53 | 7.68 | 6.95 | 8.75 | 0.31 |
| Ridge | 6.90 | 28.61 | 7.91 | 7.16 | 8.96 | 0.30 |

## Assumptions

- `promotion_date` has no duration or discount depth, so each row is treated as a one-day known event with lead/lag features around it.
- Prediction intervals are empirical planning intervals based on recent residual volatility proxies by SKU-store series.
- Prophet is optional in the prompt and was not used because the installed validated stack already covered statistical and machine-learning alternatives.
