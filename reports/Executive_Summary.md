# Executive Summary

## Business Problem

The business needs an accurate eight-week demand forecast for daily SKU-store planning. Better forecasts reduce stock-outs, prevent overproduction, improve labor and replenishment scheduling, and make promotion planning more reliable.

## Methodology

The workflow validates raw demand and promotion data, engineers calendar, lag, rolling, trend, hierarchy, and promotion features, and compares statistical baselines with regularized linear models, random forest, gradient boosting, XGBoost, LightGBM, CatBoost, and SARIMA. Validation uses expanding-window walk-forward backtesting: every fold trains only on historical information and forecasts the next 56 days.

## Key Findings

- The dataset contains 9 SKU-store series with continuous daily coverage.
- The selected model is **Seasonal Naive**, with validation WAPE of **5.71%**.
- The next eight-week forecast totals **37,596 units**.
- The highest-priority planning watchlists are captured in `outputs/business_insights.csv`.

## Recommendation

Adopt the selected model as the weekly planning forecast, use the 80% and 95% intervals to set differentiated safety stock, and review volatile SKU-store combinations after every promotion.

## Business Impact

Forecast accuracy is most valuable when translated into operations: fewer emergency replenishments, lower waste on perishable items, better production smoothing, and clearer promotion readiness.
