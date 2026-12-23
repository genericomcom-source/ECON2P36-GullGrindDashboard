"""Create forecast_2026.csv using the default (typical-weather) settings. Run with:  python make_forecast.py"""

import forecasting as F

sales, stores, calendar = F.load_raw()
history, _ = F.clean_sales(sales)
forecast = F.forecast_daily(history, calendar)  # typical weather, 3% price rise applied once

output = forecast[["date", "store_id", "forecast_total_sales"]].copy()
output["date"] = output["date"].dt.strftime("%Y-%m-%d")
output["forecast_total_sales"] = output["forecast_total_sales"].round(2)
output.to_csv("forecast_2026.csv", index=False)
print(len(output), "rows written to forecast_2026.csv")
