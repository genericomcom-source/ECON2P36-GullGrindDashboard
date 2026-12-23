"""Gull & Grind Café & Creamery: sales dashboard and 2026 forecast (Streamlit). Layout of this file: 1. constants and labels 2. small display helpers 3. cached data loading 4. one function per page 5. sidebar and page dispatch (bottom of the file)"""
#Import sections.
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import forecasting as F

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Gull & Grind Café & Creamery Dashboard",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------- 1. constants and labels
# Store codes used in the data files -> the names shown to the user.
STORE_NAMES = {
    "S01": "Downtown",
    "S02": "Port Dalhousie",
    "S03": "Niagara-on-the-Lake",
    "S04": "Brock Campus",
    "S05": "Niagara Falls",
}
# Colour palette choice, with each store keeping the same colour on every chart.
PALETTE = px.colors.qualitative.Safe
STORE_ORDER = list(STORE_NAMES.values())  # the order stores appear in every chart and legend
# Paired each store with the next colour in the palette (store name -> colour).
STORE_COLORS = {name: PALETTE[i] for i, name in enumerate(STORE_ORDER)}

# label shown to the user -> (data column, axis label with units)
MEASURES = {
    "Total sales": ("total_sales", "Sales (CAD)"),
    "Customers": ("customers", "Customers (transactions)"),
    "Coffee sales": ("coffee_sales", "Coffee sales (CAD)"),
    "Ice-cream sales": ("ice_cream_sales", "Ice-cream sales (CAD)"),
    "Food sales": ("food_sales", "Food sales (CAD)"),
}
# day and month labels in calendar order, also used to fix the order of chart axes.
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Brock University calendar codes in the data -> readable labels, in the order they appear on charts.
SESSIONS = {
    "classes": "Classes",
    "reading_week": "Reading week",
    "exams": "Exams",
    "summer_session": "Summer session",
    "break": "Break",
}
# Options for pandas resample("W-MON")
WEEKLY_OPTIONS = {"label": "left", "closed": "left"}


# ---------------------------------------------------------------- 2. Display helpers
def show_chart(fig):
    """Draw a Plotly chart at full width (the argument name differs between Streamlit versions)."""
    # Apply the shared colours and drop the legend title (it would only repeat a column name).
    fig.update_layout(colorway=PALETTE, legend_title_text="")
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:  # noqa: BLE001 
        st.plotly_chart(fig, use_container_width=True)


def show_table(table, **kwargs):
    """Draw a table at full width, with the same version fallback as show_chart."""
    try:
        st.dataframe(table, width="stretch", hide_index=True, **kwargs)
    except Exception:  # noqa: BLE001
        st.dataframe(table, use_container_width=True, hide_index=True, **kwargs)


def formatted_table(table, formats):
    """Apply a number format to each column; a column with blank cells becomes text ('n/a'). Streamlit shows a blank number as 'None', which Jordan should never see."""
    # Work on a copy so the caller/user's table is never changed.
    table = table.copy()
    # names of the columns that were turned into text because they contain blanks.
    as_text = set()
    for column, pattern in formats.items():
        # A column with blank cells would show 'None', so format it by hand and write 'n/a' for the blanks.
        if table[column].isna().any():
            table[column] = table[column].map(
                lambda value, p=pattern: "n/a" if pd.isna(value) else p.format(value)
            )
            as_text.add(column)
    # The remaining columns hold real numbers, so the table's style can format  directly
    numeric = {column: p for column, p in formats.items() if column not in as_text}
    return table.style.format(numeric)


def how_to_read(sentence):
    """The short reading guide, shown in normal text directly under a heading."""
    st.write(sentence)


def money(value):
    # {:,.0f} means thousands separators and no decimals, eg. $12,345
    return "n/a" if pd.isna(value) else f"${value:,.0f}"


def change_text(now, before):
    """Text for the small arrow under a headline number, e.g. '+3.2% vs a year earlier'."""
    # No arrow when there is nothing sensible to compare with (missing or zero earlier value)
    if before is None or pd.isna(before) or before == 0 or pd.isna(now):
        return None
    # now / before - 1 is the fractional change, the + in :+.1f always shows a sign (+3.2% or -1.4%)
    return f"{(now / before - 1) * 100:+.1f}% vs a year earlier"


# ---------------------------------------------------------------- 3. data loading (cached)
# st.cache_data keeps the result in memory so the CSV files are read & cleaned once rather than on every click
@st.cache_data
def load_data():
    """Read and clean the data once; add the readable labels the charts use."""
    sales, stores, calendar = F.load_raw()
    # Closed days become blank (NaN) instead of zero; info holds the counts shown on the About the data page.
    history, info = F.clean_sales(sales)
    # labeling: store name, weekday name, month name and month number.
    history["store"] = history["store_id"].map(STORE_NAMES)
    history["weekday"] = history["date"].dt.dayofweek.map(dict(enumerate(WEEKDAYS)))
    history["month_name"] = history["date"].dt.month.map(dict(enumerate(MONTHS, 1)))
    history["month_num"] = history["date"].dt.month
    stores["store"] = stores["store_id"].map(STORE_NAMES)
    return history, stores, calendar, info


# Cached for each combination of slider values, so going back to a setting already tried is instant.
@st.cache_data
def forecast_scenario(temp_shift, shift_months, wet_mult, apply_price):
    """2026 daily forecast for one weather scenario (cached, so sliders feel quick)."""
    # load_data() is cached, so calling it again costs almost nothing.
    history, _, calendar, _ = load_data()
    forecast = F.forecast_daily(history, calendar, temp_shift, shift_months, wet_mult, apply_price)
    forecast["store"] = forecast["store_id"].map(STORE_NAMES)
    return forecast

@st.cache_data
def model_checks():
    """R-squared of each store's regression and the out-of-sample tests on 2024 and 2025."""
    history = load_data()[0]
    fits = []
    # Refit each store's model with the same settings as the real forecast, to read off its R-squared and number of training days.
    for store, setting in F.STORE_SETTINGS.items():
        model, train = F.fit_store_model(history, store, setting["train_start"], setting["trend"])
        fits.append({"store_id": store, "r_squared": model.rsquared, "days": len(train)})
    # Three backtests stacked into one table: 2024 and 2025 with typical weather, and 2025 with the real weather (the True flag).
    tests = pd.concat(
        [F.backtest(history, 2024), F.backtest(history, 2025), F.backtest(history, 2025, True)],
        keys=["typical 2024", "typical 2025", "actual 2025"],
    )
    return pd.DataFrame(fits), tests


# A small container so every page receives the sidebar choices as one object (sel.stores, sel.start, sel.column and so on).
@dataclass
class Selection:
    """Everything the sidebar chose, plus the matching slices of the history."""

    stores: list
    start: pd.Timestamp
    end: pd.Timestamp
    measure: str
    column: str
    unit: str
    window: pd.DataFrame  # all days for the chosen stores and dates
    open_days: pd.DataFrame  # the same, open days only (used for every average)
    prior: pd.DataFrame  # the chosen stores on the same dates a year earlier


def kpis(days):
    """Headline numbers for a block of open days; missing values are skipped, not zeroed."""
    # Ratios only use days where both parts are recorded, so a missing value cannot skew them.
    with_customers = days.dropna(subset=["customers", "total_sales"])
    with_staff = days.dropna(subset=["customers", "staff_hours"])
    customers = with_customers["customers"].sum()
    staff_hours = with_staff["staff_hours"].sum()
    return {
        "sales": days["total_sales"].sum(),
        "customers": days["customers"].sum(),
        # Ratio of totals rather than an average of daily ratios, so busy days count for more; np.nan if there is nothing to divide by.
        "per_customer": with_customers["total_sales"].sum() / customers if customers else np.nan,
        "per_staff_hour": with_staff["customers"].sum() / staff_hours if staff_hours else np.nan,
    }


def resample_by_store(days, column, frequency, how, stores):
    """Daily, weekly or monthly total (or average per open day) for each store. Closed days are blank, so a period with no open days is blank rather than zero."""
    # Translate the menu choice into a pandas frequency code (D = day, W-MON = week, MS = month start).
    rule = {"Daily": "D", "Weekly": "W-MON", "Monthly": "MS"}[frequency]
    # Only weekly grouping needs the Monday-to-Sunday options.
    options = WEEKLY_OPTIONS if rule == "W-MON" else {}
    pieces = []
    for store in stores:
        # One stores daily values indexed by date, grouped into periods
        series = days[days["store"] == store].set_index("date")[column].resample(rule, **options)
        # min_count=1 makes a period with no recorded values blank instead of 0; the average already skips blanks
        values = series.sum(min_count=1) if how == "Total" else series.mean()
        # formating one row per store and period (date, value, store) for ploty
        pieces.append(values.rename("value").reset_index().assign(store=store))
    # Drop empty periods so a closed stretch shows as a gap in the line, not as zero
    return pd.concat(pieces).dropna(subset=["value"])


# ---------------------------------------------------------------- 4. pages
def page_overview(sel):
    st.title("How is each store doing?")
    st.write(
        f"Showing {sel.start:%b %d, %Y} to {sel.end:%b %d, %Y}, compared with the same dates a year earlier."
    )
    # Compared similar values so only stores open before the earlier period began (Niagara Falls opened in May 2024, so its launch would otherwise count as growth).
    # Opening date of each store, so we know which stores can be compared with a year earlier.
    opened = load_data()[1].set_index("store")["opened"].map(pd.Timestamp)
    earlier_start = sel.start - pd.DateOffset(years=1)
    # Stores that were already open when the earlier comparison period began.
    established = {store for store in sel.stores if opened[store] <= earlier_start}
    # Open days only, from the period a year earlier.
    prior_open = sel.prior[sel.prior["open"] == 1]
    # The like-for-like group: established stores that also have open days in the chosen dates.
    comparable = sorted(established & set(sel.open_days["store"]))
    # now_all covers every chosen store (the big numbers); now and before cover only the comparable stores (the year-earlier percentage).
    now_all = kpis(sel.open_days)
    now = kpis(sel.open_days[sel.open_days["store"].isin(comparable)])
    before = kpis(prior_open[prior_open["store"].isin(comparable)])

    # Builds the small percentage under each big number; None hides it when no store is comparable.
    def delta(key):
        return change_text(now[key], before[key]) if comparable else None

    # Four headline numbers across the top of the page.
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total sales", money(now_all["sales"]), delta("sales"))
    c2.metric("Customers", f"{now_all['customers']:,.0f}", delta("customers"))
    c3.metric("Sales per customer", f"${now_all['per_customer']:,.2f}", delta("per_customer"))
    c4.metric(
        "Customers per staff hour", f"{now_all['per_staff_hour']:.2f}", delta("per_staff_hour")
    )
    # Footnote saying which stores the percentages cover (and which were left out).
    note = "Percentages compare only stores that were open for the whole earlier period"
    left_out = [s for s in sel.stores if s not in established]
    if left_out:
        note += f" (left out: {', '.join(left_out)})"
    st.caption(note + ". Closed days and missing values are skipped, not counted as zero.")

    st.subheader("Store by store")
    how_to_read(
        'Each row represents the data for one store, with the change columns comparing its total sales with the same dates a year earlier, showing "n/a" when the store was not yet open for the whole of that earlier period.',
    )
    # Build one table row per store: its own numbers and its change on a year earlier.
    rows = []
    for store in sel.stores:
        days = sel.open_days[sel.open_days["store"] == store]
        days_before = prior_open[prior_open["store"] == store]
        # a = the chosen dates, b = the same dates a year earlier.
        a, b = kpis(days), kpis(days_before)
        # Show a change only if the store was open for the whole earlier period and had sales then
        has_year_earlier = store in established and b["sales"] > 0
        rows.append(
            {
                "Store": store,
                "Total sales ($)": a["sales"],
                "Change vs year earlier": (
                    a["sales"] / b["sales"] - 1 if has_year_earlier else np.nan
                ),
                "Customers": a["customers"],
                "Sales per customer ($)": a["per_customer"],
                "Customers per staff hour": a["per_staff_hour"],
                "Open days": len(days),
            }
        )
    # Number format for each column, {:+.1%} shows a sign and one decimal place as a percentage (+1.6%).
    formats = {
        "Total sales ($)": "{:,.0f}",
        "Change vs year earlier": "{:+.1%}",
        "Customers": "{:,.0f}",
        "Sales per customer ($)": "{:.2f}",
        "Customers per staff hour": "{:.2f}",
        "Open days": "{:,.0f}",
    }
    show_table(formatted_table(pd.DataFrame(rows), formats))

    st.subheader(f"Where the stores are: {sel.measure.lower()}")
    how_to_read(
        f"Larger circles represent stores with {'more' if sel.measure == 'Customers' else 'larger'} {sel.measure.lower()} over the chosen dates."
    )
    # Total of the chosen measure for each store joined to the store's latitude & longitude for the map.
    totals = sel.open_days.groupby("store")[sel.column].sum().rename("total").reset_index()
    totals = totals.merge(load_data()[1], on="store")
    # Circle size maker - the biggest store maxes at 2000, others scale down in proportion to it, and none goes below 200 to make sure its visible as a min.
    totals["size"] = 200 + 1800 * totals["total"] / max(totals["total"].max(), 1)
    # Older Streamlit versions cannot size the circles, so fall back to a plain map.
    try:
        st.map(totals, latitude="latitude", longitude="longitude", size="size")
    except TypeError:  # very old Streamlit versions have no size option
        st.map(totals, latitude="latitude", longitude="longitude")


def page_trends(sel):
    st.title("Sales over time")
    how_to_read(
        "Each line represents a store over a given period of time, with a gap meaning the store was closed for the indicated period. Weeks run Monday to Sunday and are labelled by their Monday as a starting benchmark.",
    )
    # Two menus side by side and how to group the dates, plus whether to add the days up or average them.
    left, right = st.columns(2)
    frequency = left.radio("Group by", ["Daily", "Weekly", "Monthly"], index=2, horizontal=True)
    how = right.radio("Show", ["Total", "Average per open day"], horizontal=True)

    series = resample_by_store(sel.window, sel.column, frequency, how, sel.stores)
    # Nothing to plot, for example every chosen store was closed on every chosen date.
    if series.empty:
        st.info("No open days in this selection.")
        return
    # The y-axis label says whether the line is a total or an average per open day.
    axis_label = sel.unit if how == "Total" else f"Average per open day, {sel.unit}"
    fig = px.line(
        series,
        x="date",
        y="value",
        color="store",
        color_discrete_map=STORE_COLORS,
        category_orders={"store": STORE_ORDER},
        # Dots on weekly and monthly lines only; a daily line has too many points for dots.
        markers=(frequency != "Daily"),
        labels={"date": "Date", "value": axis_label},
        title=f"{sel.measure}: {frequency.lower()} {how.lower()}",
    )
    show_chart(fig)


def page_patterns(sel):
    st.title("When are we busy and when are we quiet?")
    how_to_read(
        "Each bar represents an average over open days. Hover over a select bar to see how many days it is based on. Note - a store that is closed on a holiday or in a session has no bar for it.",
    )
    # Which calendar feature to group the open days by.
    by = st.selectbox(
        "Compare the average open day by",
        ["Day of week", "Month", "Holiday", "Festival", "Brock session"],
    )
    # Work on a copy; a 'group' column is added below to hold the chosen grouping.
    days = sel.open_days.copy()
    if by == "Day of week":
        days["group"], order = days["weekday"], WEEKDAYS
    elif by == "Month":
        days["group"], order = days["month_name"], MONTHS
    elif by == "Holiday":
        # days with no holiday listed are ordinary days, holidays follow in alphabetical order.
        days["group"] = days["holiday"].fillna("Ordinary day")
        order = ["Ordinary day"] + sorted(days["holiday"].dropna().unique())
    elif by == "Festival":
        # 'event' holds the festival name (eg Henley Regatta, Grape & Wine, Icewine) and is blank on other days
        days["group"] = days["event"].fillna("No festival")
        order = ["No festival"] + sorted(days["event"].dropna().unique())
    else:
        # brock session codes become readable labels (Classes, Exams, ect).
        days["group"] = days["brock_session"].map(SESSIONS)
        order = list(SESSIONS.values())

    # Average and number of open days for each store within each group, making the count showing on a mouse hover.
    summary = days.groupby(["store", "group"])[sel.column].agg(["mean", "count"]).reset_index()
    # Drop store-and-group pairs with no recorded values, so there aren't any empty bars.
    summary = summary.dropna(subset=["mean"])
    summary = summary.rename(columns={"mean": "Average per open day", "count": "Days in average"})
    if summary.empty:
        st.info("No open days in this selection.")
        return
    fig = px.bar(
        summary,
        x="group",
        y="Average per open day",
        color="store",
        color_discrete_map=STORE_COLORS,
        barmode="group",
        category_orders={"group": order, "store": STORE_ORDER},
        hover_data={"Days in average": True},
        labels={"group": by, "Average per open day": f"Average per open day, {sel.unit}"},
        title=f"Average {sel.measure.lower()} on an open day, by {by.lower()}",
    )
    show_chart(fig)


# ---- weather page: how strongly temperature moves each product ----
def temperature_sensitivity(open_days):
    """% change in an average open day per +10 °C, compared within the same month. Comparing days in the same month stops the winter-vs-summer gap from driving the answer."""
    rows = []
    for store, days in open_days.groupby("store"):
        for product, (column, _) in MEASURES.items():
            # Keep days where both the measure and the temperature are recorded
            x = days.dropna(subset=[column, "temp"])
            # Skipping "thin data", meaning under 30 days, or a measure that is always zero, would give a meaningless percentage.
            if len(x) < 30 or x[column].mean() == 0:
                continue
            # Subtract each month's average from every day's temperature (temp_gap) and from its sales (value_gap), so a day is only compared with other days of the same month.
            temp_gap = x["temp"] - x.groupby("month_num")["temp"].transform("mean")
            value_gap = x[column] - x.groupby("month_num")[column].transform("mean")
            # The slope (extra sales per +1 °C) is cov(value_gap, temp_gap) / var(temp_gap), the least-squares slope once month averages are removed and the check avoids dividing by zero.
            if temp_gap.var() > 0:
                slope = temp_gap.cov(value_gap) / temp_gap.var()
                rows.append(
                    {
                        "Store": store,
                        "Product": product,
                        # Slope * 10 is the change per +10 °C. dividing by the average open day and multiplying by 100 turns it into a percentage.
                        "% change per +10 °C": slope * 10 / x[column].mean() * 100,
                    }
                )
    return pd.DataFrame(rows)


def page_weather(sel):
    st.title("How much does the weather matter?")
    # Days with both the chosen measure and a temperature recorded.
    days = sel.open_days.dropna(subset=[sel.column, "temp"]).copy()
    all_temps = load_data()[0]["temp"]
    low, high = float(np.floor(all_temps.min())), float(np.ceil(all_temps.max()))
    left, right = st.columns(2)
    # A range slider returns (low, high) - both ends starting fully open.
    temp_range = left.slider("Daily high temperature (°C)", low, high, (low, high))
    # The rainfall (mm of rain or melted snow) at which a day counts as wet for raindy day chart.
    wet_mm = right.slider(
        "Count a day as rainy or snowy if precipitation is at least (mm)", 0.1, 10.0, 1.0, 0.1
    )
    # Keeping only the days inside the chosen temperature range.
    days = days[(days["temp"] >= temp_range[0]) & (days["temp"] <= temp_range[1])]
    if days.empty:
        st.info("No open days in this selection.")
        return

    st.subheader("Sales and temperature, store by store")
    how_to_read(
        "Each dot represents one open day, with the black line representing the average relationship between them. Note - warm days are also summer days, so part of each slope is the season (eg, Brock is quiet in summer), thus the last chart on this page compares days within the same month to remove the effect.",
    )
    # Settings shared by the trend-line chart and its fallback below, with facet_col drawing one panel per store, wrapping after 3 panels.
    scatter_options = {
        "x": "temp",
        "y": sel.column,
        "color": "store",
        "color_discrete_map": STORE_COLORS,
        "facet_col": "store",
        "facet_col_wrap": 3,
        "category_orders": {"store": STORE_ORDER},
        "height": 560,
        "opacity": 0.45,
        "labels": {"temp": "Daily high temperature (°C)", sel.column: sel.unit},
        "title": f"{sel.measure} on open days against the daily high temperature",
    }
    # trendline="ols" adds the straight best-fit line (it needs the statsmodels package); if it cannot be fitted, plot the dots alone. As an aside if this is ever read, reading & using stuff like regressions and OLS outside of econometrics is flashbanging me with PTSD.
    try:
        fig = px.scatter(days, trendline="ols", trendline_color_override="black", **scatter_options)
    except Exception:  # noqa: BLE001  (not enough points for a trend line)
        fig = px.scatter(days, **scatter_options)
    fig.update_layout(showlegend=False)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    show_chart(fig)

    st.subheader("Rainy days compared with dry days")
    how_to_read(
        "Comparison of the two bars for each store representing a binary value of either Rainy/Snowy or Dry days. Hover to see how many days each is based on."
    )
    # Label each day 'Rainy or snowy' or 'Dry' using the slider's threshold.
    days["Day type"] = np.where(days["precip_mm"] >= wet_mm, "Rainy or snowy", "Dry")
    # Average (and number of days) for each store and day type.
    rain = days.groupby(["store", "Day type"])[sel.column].agg(["mean", "count"]).reset_index()
    rain = rain.rename(columns={"mean": "Average per open day", "count": "Days in average"})
    fig = px.bar(
        rain,
        x="store",
        y="Average per open day",
        color="Day type",
        barmode="group",
        category_orders={"store": STORE_ORDER},
        hover_data={"Days in average": True},
        labels={"store": "Store", "Average per open day": f"Average per open day, {sel.unit}"},
        title=f"Average {sel.measure.lower()}: rainy or snowy days against dry days",
    )
    show_chart(fig)

    st.subheader("How strongly does temperature move each product?")
    how_to_read(
        "A bar above zero means the product sells more on warmer days than on cooler days of the same month, representing a degree of correlation relative to the size of the bar most evidenced by ice cream sales.",
    )
    # This uses all chosen open days, not the temperature-range slider, because it needs enough days within each month.
    sensitivity = temperature_sensitivity(sel.open_days)
    # Not enough days (about a month is needed) to calculate anything substantive
    if sensitivity.empty:
        st.info("Widen the date range to see this chart (it needs about a month of open days).")
        return
    fig = px.bar(
        sensitivity,
        x="Store",
        y="% change per +10 °C",
        color="Product",
        barmode="group",
        category_orders={"Store": STORE_ORDER},
        labels={"% change per +10 °C": "Change in an average open day per +10 °C (%)"},
        title="Effect of a warmer day, compared with other days in the same month",
    )
    show_chart(fig)


def page_efficiency(sel):
    st.title("Are we running efficiently?")
    # Weekly or monthly grouping, monthly set as the default.
    frequency = st.radio("Group by", ["Weekly", "Monthly"], index=1, horizontal=True)
    rule = "W-MON" if frequency == "Weekly" else "MS"
    options = WEEKLY_OPTIONS if rule == "W-MON" else {}

    def ratio_by_store(numerator, denominator):
        """Sum of numerator / sum of denominator per period, using days with both recorded."""
        pieces = []
        for store in sel.stores:
            days = sel.open_days[sel.open_days["store"] == store]
            days = days.dropna(subset=[numerator, denominator]).set_index("date")
            top = days[numerator].resample(rule, **options).sum()
            bottom = days[denominator].resample(rule, **options).sum().replace(0, np.nan)
            pieces.append((top / bottom).rename("value").reset_index().assign(store=store))
        return pd.concat(pieces).dropna(subset=["value"])

    per_customer = ratio_by_store("total_sales", "customers")
    per_staff_hour = ratio_by_store("customers", "staff_hours")
    if per_customer.empty:
        st.info("No open days in this selection.")
        return

    for data, heading, title, label, sentence in [
        (
            per_customer,
            "What we earn per customer",
            f"What we earn per customer ({frequency.lower()})",
            "Sales per customer (CAD)",
            "Each line is a ratio of sales divided by customers, with a larger number indicating higher efficiency. Note - the surge in the middle likely originates from summer time ice cream orders.",
        ),
        (
            per_staff_hour,
            "How many customers each staff hour serves",
            f"How many customers each staff hour serves ({frequency.lower()})",
            "Customers per staff hour",
            "Each line represents how many customers each staff hour serves. Note - the fall in Brock Campus location hours likely correlates to summer months, where student demand thusly falls.",
        ),
    ]:
        st.subheader(heading)
        how_to_read(sentence)
        fig = px.line(
            data,
            x="date",
            y="value",
            color="store",
            color_discrete_map=STORE_COLORS,
            category_orders={"store": STORE_ORDER},
            markers=True,
            labels={"date": "Date", "value": label},
            title=title,
        )
        show_chart(fig)


def comparison_by_period(sel, forecast, view, combine):
    """2025 actual and 2026 forecast side by side, by week or month (one row per period)."""
    history = load_data()[0]
    # 2025 actuals with the 2026 forecast, each limited to the stores chosen in the sidebar.
    actual = history[(history["store"].isin(sel.stores)) & (history["date"].dt.year == 2025)]
    planned = forecast[forecast["store"].isin(sel.stores)]

    # Added daily values up into weeks or months - shift_days moves the 2025 weeks forward so they sit over the matching 2026 weeks.
    def add_up(days, column, shift_days=0):
        series = days.set_index("date")[column]
        if view == "Weekly":
            totals = series.resample("W-MON", **WEEKLY_OPTIONS).sum()
            totals.index = totals.index + pd.Timedelta(days=shift_days)
            return totals
        totals = series.resample("MS").sum()
        # Monthly rows are matched by month number (1 to 12) so the two years line up.
        totals.index = totals.index.month
        return totals

    pieces = []
    # Either one block of rows for all chosen stores added together, or one block per store.
    for name in ["Selected stores"] if combine else sel.stores:
        if combine:
            actual_part, planned_part = actual, planned
        else:
            actual_part = actual[actual["store"] == name]
            planned_part = planned[planned["store"] == name]
        a = add_up(actual_part, "total_sales", 364).rename("2025 actual")
        f = add_up(planned_part, "forecast_total_sales").rename("2026 forecast")
        table = pd.concat([a, f], axis=1)
        table.index.name = "period"
        pieces.append(table.reset_index().assign(store=name))
    combined = pd.concat(pieces)
    if view == "Monthly":
        # Turn month numbers back into names (Jan, Feb and so on) for display.
        combined["period"] = combined["period"].map(dict(enumerate(MONTHS, 1)))
    return combined


def page_forecast(sel):
    st.title("What should we expect in 2026?")
    st.write(
        "The forecast follows the 2026 calendar (closures, promotions, holidays, festivals, Brock session) and assumes typical weather. Use the controls for weather what-ifs."
    )
    # Scenario controls in three columns (c): temperature, rain, and price and view.
    c1, c2, c3 = st.columns(3)
    shift = c1.slider("Warmer or cooler than typical (°C)", -5.0, 5.0, 0.0, 0.5)
    shifted_months = c1.multiselect("…in these months", MONTHS, default=["Jun", "Jul", "Aug"])
    # Scales the typical chance of rain: 100% is a normal year, 50% half as many rainy days & 200% twice as many.
    rain_percent = c2.slider("Rainy days compared with a typical year (%)", 50, 200, 100, 10)
    combine = c2.checkbox("Add the selected stores together", value=True)
    apply_price = c3.checkbox("Include the 3% price increase from 1 April 2026", value=True)
    view = c3.radio("Show", ["Monthly", "Weekly"], horizontal=True)

    # Month names -> numbers 1 to 12 for cache in tuple.
    month_numbers = tuple(MONTHS.index(m) + 1 for m in shifted_months)
    scenario = forecast_scenario(shift, month_numbers, rain_percent / 100, apply_price)
    typical = forecast_scenario(0.0, (6, 7, 8), 1.0, apply_price)
    history = load_data()[0]
    actual_2025 = history[(history["store"].isin(sel.stores)) & (history["date"].dt.year == 2025)]
    # Totals for the chosen stores: this scenario, the typical-weather baseline, and the 2025 actuals.
    total_2026 = scenario.loc[scenario["store"].isin(sel.stores), "forecast_total_sales"].sum()
    total_typical = typical.loc[typical["store"].isin(sel.stores), "forecast_total_sales"].sum()
    total_2025 = actual_2025["total_sales"].sum()

    # Three headline boxes: the scenario forecast, last year's actual, and what the weather choices add or remove.
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "2026 forecast (selected stores)",
        money(total_2026),
        f"{(total_2026 / total_2025 - 1) * 100:+.1f}% vs 2025 actual" if total_2025 else None,
    )
    m2.metric("2025 actual", money(total_2025))
    m3.metric(
        "Effect of your weather choices",
        money(total_2026 - total_typical),
        (
            f"{(total_2026 / total_typical - 1) * 100:+.1f}% vs typical weather"
            if total_typical
            else None
        ),
    )

    st.subheader("2025 actual and 2026 forecast")
    how_to_read(
        "The solid line represents what happened in 2025, and the dashed line represents the 2026 forecast given the inputted variables. The resulting gap between them is the expected change; the first and last weeks of a year are partial weeks.",
    )
    # One row per period (and per store, if not combined) with both years' totals.
    comparison = comparison_by_period(sel, scenario, view, combine)
    long = comparison.melt(
        id_vars=["period", "store"],
        value_vars=["2025 actual", "2026 forecast"],
        var_name="Series",
        value_name="Sales",
    )
    x_label = (
        "Month" if view == "Monthly" else "Week starting (2026 dates; 2025 lined up by weekday)"
    )
    fig = px.line(
        long,
        x="period",
        y="Sales",
        # Combined: colour separates the two years. Per store: colour separates the stores and the dash style separates the years.
        color="Series" if combine else "store",
        color_discrete_map=None if combine else STORE_COLORS,
        category_orders={"store": STORE_ORDER},
        line_dash="Series",
        markers=True,
        labels={"period": x_label, "Sales": "Total sales (CAD)"},
        title=f"2025 actual and 2026 forecast: {view.lower()} total sales",
    )
    if view == "Monthly":
        # Keep the months in calendar order rather than the order they appear in the data.
        fig.update_xaxes(categoryorder="array", categoryarray=MONTHS)
    show_chart(fig)

    period_name = "Month" if view == "Monthly" else "Week starting"
    table = comparison.rename(columns={"period": period_name, "store": "Store"})
    # Change = forecast / actual - 1; a zero 2025 value becomes blank so there is no divide-by-zero.
    table["Change"] = table["2026 forecast"] / table["2025 actual"].replace(0, np.nan) - 1
    table = table[["Store", period_name, "2025 actual", "2026 forecast", "Change"]]
    formats = {"2025 actual": "${:,.0f}", "2026 forecast": "${:,.0f}", "Change": "{:+.1%}"}
    show_table(formatted_table(table, formats))

    # Daily forecast for the current scenario as a CSV: dates as plain text, sales rounded to cents.
    download = scenario[["date", "store_id", "forecast_total_sales"]].copy()
    download["date"] = download["date"].dt.strftime("%Y-%m-%d")
    st.download_button(
        "Download this scenario's daily forecast (CSV)",
        download.round(2).to_csv(index=False),
        "forecast_scenario.csv",
        "text/csv",
    )
    # The written notes on model fit, the price increase and the method sit below the table.
    explain_forecast()


def explain_forecast():
    """Plain-language notes on model fit, the price increase and the method."""
    # fits = R-squared for each store; tests = the backtests on 2024 and 2025 (both cached).
    fits, tests = model_checks()
    st.subheader("How well does the model fit?")
    typical = tests.loc[["typical 2024", "typical 2025"]].reset_index(level=0, drop=True)
    st.write(
        "R-squared is a score from 0% to 100% for how closely the model matches past sales: 100% would be a perfect match, and 0% would be no better than guessing the average."
    )
    #  R-squared per store, then its weekly error in the 2024 and 2025 tests.
    for _, row in fits.iterrows():
        name = STORE_NAMES[row["store_id"]]
        text = f"**{name}:** R-squared {row['r_squared'] * 100:.0f}%. The model explains about that much of the day-to-day ups and downs in this store's sales over the {row['days']} open days it learned from."
        # This store's test errors by year; empty for Niagara Falls, which has no fair test.
        errors = typical[typical["store_id"] == row["store_id"]].set_index("year")["weekly_error"]
        if len(errors):
            text += f" Tested on past years with typical weather, its weekly forecasts were off by {errors[2024]:.1f}% (2024) and {errors[2025]:.1f}% (2025) on average."
        else:
            text += " It has too little history for a fair test, so expect larger errors."
        st.markdown(text)
    overall = typical[typical["store_id"] == "All four"].set_index("year")["weekly_error"]
    with_actual = tests.loc["actual 2025"].set_index("store_id").loc["All four", "weekly_error"]
    st.write(
        f"Across the four older stores the average weekly error was {overall[2024]:.1f}% in 2024 and {overall[2025]:.1f}% in 2025 (for reference, copying last year's weekday sales scores about 13% in the course's own scoring). Part of that error is the weather: with 2025's real weather supplied, the 2025 error falls to {with_actual:.1f}%. R-squared says how well the model explains the past; the tests are the better guide to a new year."
    )

    st.subheader("How the price increase is handled")
    st.write(
        "The model learns from past sales, which already include earlier price changes, and each store's level is held flat at where the history ended instead of extending past growth. The 3% increase is then applied once, as a multiplier on every forecast day from 1 April 2026. It assumes customers do not buy less because of the higher prices."
    )
    st.subheader("How the forecast is made")
    st.write(
        "Each store gets its own forecasting model, because the stores behave so differently. For each store, the model looks at how sales moved on past open days with the day of the week, month, holidays, festivals, Brock's calendar, promotions, temperature and rain, then applies those patterns to the 2026 calendar. Closed days are forecast at zero. Weather is the 2022 to 2025 average for each date. Downtown, Port Dalhousie, Niagara-on-the-Lake and Brock learn from the last two years, and Niagara Falls learns from November 2024 onwards, after its opening ramp-up."
    )


def page_about(sel):
    history, _, _, info = load_data()
    st.title("About the data")
    st.write(
        "The data are simulated daily sales for five Gull & Grind shops from 2022 to 2025, plus the 2026 calendar. Here is what was unusual and what was done about it."
    )
    st.subheader("Closed days")
    closed = pd.DataFrame(
        [
            {
                "Store": STORE_NAMES[store],
                "Closed days": count,
                "Days in history": int((history["store_id"] == store).sum()),
            }
            for store, count in sorted(info["closed_by_store"].items())
        ]
    )
    show_table(closed)
    st.write(
        f"{info['closed_days']:,} of {info['rows']:,} store-days were closed. The raw file records them as zeros, but a closed day is not a slow day, so this app treats their sales, customers and staff hours as blank and every average uses open days only. Port Dalhousie closes from November to March, the Brock store is closed most weekends and holidays, and Downtown closed for about two weeks in February 2023. Niagara Falls opened on 17 May 2024, so it has the least history."
    )
    st.subheader("Missing values")
    missing = info["missing_sales_days"].copy()
    missing["Store"] = missing["store_id"].map(STORE_NAMES)
    missing["Date"] = missing["date"].dt.strftime("%Y-%m-%d")
    st.write(
        f"{len(missing)} days when a store was open have no sales or customer figures. They are left blank, not set to zero, so they are skipped in averages, totals and the forecast model (under 0.2% of open days). Staff hours were recorded on those days."
    )
    show_table(missing[["Date", "Store"]])
    st.write(
        f"Temperature is missing on {info['missing_temp_dates']} dates ({info['missing_temp_rows']} store-days). Weather is one regional series, so each gap was filled by interpolating between the neighbouring days."
    )
    st.subheader("Other things to know")
    st.markdown(
        "- Prices drifted up during 2022 to 2025, so sales per customer partly reflects price changes, not only what customers bought.\n- Sales per customer is higher in summer because ice cream is added to orders.\n- Niagara Falls has about 19 months of history, so comparisons with a year earlier start in mid-2025."
    )


# ---------------------------------------------------------------- 5. sidebar and dispatch
# Sidebar label -> the function that draws that page; the label is also what st.session_state['page'] holds.
PAGES = {
    "General Overview": page_overview,
    "Sales Over Time": page_trends,
    "Activity Analysis": page_patterns,
    "Weather Impact": page_weather,
    "Financial Efficiency": page_efficiency,
    "2026 Forecast": page_forecast,
    "About the data": page_about,
}
USES_MEASURE = {
    "General Overview",
    "Sales Over Time",
    "Activity Analysis",
    "Weather Impact",
}  # categories the measure menu affects


def build_selection(page):
    """Draw the sidebar controls and return what the user chose (or stop with a hint)."""
    history = load_data()[0]
    st.sidebar.title("Gull & Grind Café & Creamery")
    st.sidebar.divider()
    st.sidebar.header("Dashboard")
    # key='page' saves the choice in st.session_state so it goes through each rerun stored (it is read again at the bottom of this file).
    st.sidebar.radio("Category", list(PAGES), key="page")
    st.sidebar.markdown("---")
    # All five stores are ticked by default.
    stores = st.sidebar.multiselect(
        "Stores", list(STORE_NAMES.values()), default=list(STORE_NAMES.values())
    )
    first, last = history["date"].min().date(), history["date"].max().date()
    # Default range is 1 Jan 2025 to the end of the data; the picker is greyed out on the forecast page, which always covers all of 2026.
    picked = st.sidebar.date_input(
        "Date range",
        value=(pd.Timestamp("2025-01-01").date(), last),
        min_value=first,
        max_value=last,
        disabled=page == "2026 Forecast",
    )
    # The measure menu is greyed out on pages that do not use it.
    measure = st.sidebar.selectbox("Measure", list(MEASURES), disabled=page not in USES_MEASURE)
    st.sidebar.caption(
        "Stores apply to every category. The date range applies to every category except the 2026 Forecast, and the measure applies to General Overview, Sales Over Time, Activity Analysis and Weather Impact."
    )
    # st.stop() ends the script early, so the page below never runs without a valid selection.
    if not stores:
        st.warning("Choose at least one store in the sidebar.")
        st.stop()
    if len(picked) != 2:
        st.info("Pick both a start date and an end date in the sidebar.")
        st.stop()

    start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])
    in_stores = history["store"].isin(stores)
    window = history[in_stores & (history["date"] >= start) & (history["date"] <= end)]
    prior_dates = (history["date"] >= start - pd.DateOffset(years=1)) & (
        history["date"] <= end - pd.DateOffset(years=1)
    )
    column, unit = MEASURES[measure]
    return Selection(
        stores=stores,
        start=start,
        end=end,
        measure=measure,
        column=column,
        unit=unit,
        window=window,
        open_days=window[window["open"] == 1],
        prior=history[in_stores & prior_dates],
    )


# Run order on every click: read the page picked in the sidebar (on the very first run nothing is picked yet, so General Overview is used), draw the sidebar, then call that page's function
current_page = st.session_state.get("page", "General Overview")
selection = build_selection(current_page)
# Look up the chosen page's function and call it with the sidebar selection as noted above psuedo cache
PAGES[st.session_state["page"]](selection)
