# Gull & Grind Sales Dashboard

This dashboard lets you explore four years of daily sales (2022 to 2025) for the five Gull & Grind Café & Creamery shops, and see a forecast of sales for every store and every day of 2026. You never need to write any code: everything is done by clicking, choosing from menus and moving sliders.

## What the app does

- Shows how each store is doing and how it compares with a year earlier.
- Shows when the stores are busy and quiet, how much the weather matters, and how efficiently the stores run.
- Forecasts 2026 sales for every store and day, next to what actually happened in 2025, with "what if" controls for a hotter, cooler or rainier summer.
- Explains how the data were cleaned and how far the forecast can be trusted.

**Starting the dashboard.** Open the project in your coding editor and click in the terminal (the command box, usually at the bottom of the screen). Type the first line below and press Enter, wait for it to finish, then type the second line and press Enter. The first line installs the add-ons the dashboard needs in order to run in the first place, whereas the second starts the dashboard and opens it in your web browser (if you have run the first line, you only need to run the second going forwards, but its best to do both just in case).

```
pip install -r requirements.txt
streamlit run app.py
```

The menu on the left side of the screen (headed Gull & Grind Café & Creamery, then Dashboard) works in every category. It lets you choose the category, the stores, the dates and what to measure (customers, total sales, or coffee, ice-cream or food sales). The stores apply to every category. The dates apply to every category except the 2026 Forecast. The measure applies to General Overview, Sales Over Time, Activity Analysis and Weather Impact.

## How to use each page

Every chart has a short reading note directly under its heading in order to help explain what you are seeing.

1. **General Overview**: The main numbers (total sales, customers, sales per customer and customers per staff hour), each compared with the same dates a year earlier, plus a table by store and a map of the stores. The year-earlier comparison only includes stores that were open for the whole earlier period, so Niagara Falls (opened May 2024) is left out of a 2025 versus 2024 comparison instead of its opening counting as growth.
2. **Sales Over Time**: How the chosen measure moves over time, by day, week or month, with all stores on one chart.
3. **Activity Analysis**: What a typical open day looks like by day of the week, month, holiday, festival (Henley Regatta, Grape & Wine, Icewine) or Brock University session.
4. **Weather Impact**: How sales move with temperature in each store, how rainy days compare with dry days, and which products react most to a warmer day. Sliders above let you narrow the temperatures and choose what counts as a rainy day for your output.
5. **Financial Efficiency**: What each store earns per customer, and how many customers each staff hour serves.
6. **2026 Forecast**: 2025 actual sales and the 2026 forecast on one chart (by month or by week), with the numbers in a table. Sliders let you try a warmer or cooler summer and more or fewer rainy days, and a tick box switches the 3% price increase on or off. You can download the result if wanted too!
7. **About the data**: Background for input data, analyzing how many days were closed, which values were missing, and what was done about them.

## Forecast method and model fit

**How the forecast is made.** Each store gets its own forecasting model, because the five stores behave like five different businesses due to their own specialites, locations, and other factors. For each store, the model looks at its past open days and works out how much sales usually move with the day of the week, the month, holidays, festivals, Brock's calendar, promotions, temperature and rain. It then applies those patterns to the 2026 calendar to estimate every day. Days the calendar shows as closed are forecast at zero.

**Why not one model for all stores.** The stores' patterns are too different to share one model as reference above. Downtown is busiest from Wednesday to Friday, the tourist stores and Port Dalhousie are busiest at weekends, and Brock is closed at weekends.

**Which past years it learns from.** Downtown, Port Dalhousie, Niagara-on-the-Lake and Brock learn from their last two years (2024 and 2025), and the forecast assumes no further growth beyond where 2025 ended. I tried benchmarking from one, two or three years, and with growth continuing, fading or switched off, by pretending it was January 2024 and then January 2025; learning from two years with no further growth was best in 2024 and within 0.1 percentage points of the best in 2025. Niagara Falls opened in May 2024, so its first months were an unusual start-up period; it learns only from November 2024 onwards.

**Weather.** By default each 2026 date uses the average temperature and the average chance of rain for that time of year in 2022 to 2025. The sliders on the forecast page change this. With a summer that is 3 °C warmer, the forecast total rises by about 5% (Port Dalhousie about 16%, Niagara Falls 9%, Niagara-on-the-Lake 5%, Downtown 2%, Brock under 1%). With 50% more rainy days it falls by ~2.5%.

**The 3% price increase.** Past sales already include earlier price changes, and the forecast does not assume any further growth, so the 3% increase on 1 April 2026 is added once, to every forecast day from that date. It assumes customers do not buy less because prices are higher.

**How well it fits.**

*Fit to the past.* R-squared is a score from 0% to 100% for how closely the model matches past sales: 100% is a perfect match, and 0% is no better than guessing the average. The scores are Downtown 82%, Port Dalhousie 93%, Niagara-on-the-Lake 94%, Brock 96% and Niagara Falls 96%. A high score shows the model describes the past well, but not that it will predict the future equally well.

*Test on a "new" year.* To test honestly, I forecast a whole year using only the years before it, with typical weather (the same way the real forecast works), and compared it with what really happened. The average weekly miss across the four older stores was 8.9% for 2024 and 8.3% for 2025. By store (2024 and 2025): Downtown 9.9% and 8.7%, Port Dalhousie 13.1% and 12.9%, Niagara-on-the-Lake 7.6% and 6.9%, Brock 6.7% and 6.5%. The assignment gives about 13% for simply copying last year's sales from the same weekday. If the real weather had been known, the 2025 miss would have been 6.5%, so about two points is weather that nobody can know in advance.

**Things to keep in mind.**

- Port Dalhousie is the hardest to predict because its sales react so strongly to the weather.
- Niagara Falls has only 14 months of useful history, thus its forecast is the least certain compared to the other locations.
- Large weather changes (several degrees) go beyond what the history has shown and should be treated as rough guides. Warm and cool days within the same month point the same way as the forecast (Port Dalhousie most sensitive, Downtown least), but the exact percentages differ.

The forecast file `forecast_2026.csv` is created by `make_forecast.py` using the default average-weather settings. It has 1,825 rows, one for each store and day in the 2026 calendar, with no gaps.

## Closed days and missing values

1,111 of the 6,438 store-days in the history were closed (Port Dalhousie 605, Brock 478, Downtown 22, Niagara-on-the-Lake 4, Niagara Falls 2). The original file records closed days as zero sales, which would wrongly look like very slow days. The dashboard treats them as blank, so every average uses open days only, and the forecast sets closed days to zero from the 2026 calendar.

8 days when a store was open have no sales or customer figures (0.15% of open days). They are left blank rather than counted as zero, so they are skipped in averages, totals and the forecast. The About the data page lists them.

The temperature is missing on 7 dates (30 store-days). Weather is the same for every store on a given day, so each gap was filled with a value between the days either side.

## AI-use statement

I have used Lumial, Claude, and Github Agent in order to retrieve relevant course/rubric information, advise & assemble proposals for particular code segments/tricky areas, and implement repeat code blocks & work through errors respectively, with the occasional run-through from Claude -> Github Agent and vice versa, just in case.
